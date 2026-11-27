"""
Point 4 — Narrative Pipeline v2 (Architecture B: Claim-First -> Prototype-Guided Grounding)
STEP 2 (v2): Data-Driven ASRS Prototype Retrieval (fit strictly on ASRS_train) +
Focused Top-K Zero-Shot LLM Selection (with NONE option).

Bridges the abstraction gap between free-text causal phrases (e.g., 'engine quit',
'alt field circuit breaker tripped', 'vehicle on runway') and abstract ASRS taxonomy
nodes (e.g., 'Problem.Failed', 'Anomaly.Aircraft Equipment.Critical',
'Anomaly.Conflict.Ground Conflict, Critical') WITHOUT few-shot examples and WITHOUT
overwhelming a small 4B LLM with 165 labels at once.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
from causal_tiers import get_macro_group, get_tier
from step1_claim_extraction import DEFAULT_MODEL, call_ollama_structured

DAG_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "../causal_discovery/outputs/dagma_biased_diagnostics/dag_dagma_biased_tiered.gml",
    )
)
TRAIN_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../data/datasets/ASRS_train.csv")
)

STEP2_RERANK_SYSTEM = """You are an aviation safety taxonomy coder.
For each extracted phrase (with its narrative quote), you are given a SHORT list of candidate ASRS taxonomy nodes.

STRICT RULES:
1. Choose the SINGLE candidate node that best captures the aviation safety meaning of the phrase at the ASRS taxonomy level (applying standard taxonomic abstraction from specific events/components to their corresponding ASRS category).
2. Return "NONE" ONLY if none of the candidates genuinely applies to the phrase.
3. Copy the chosen node name CHARACTER-FOR-CHARACTER from that phrase's candidate list (or "NONE").
4. Assign confidence: "high", "medium", or "low".
5. Output ONLY valid JSON matching the schema."""

STEP2_RERANK_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "mappings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "matched_node": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["id", "matched_node", "confidence"],
            },
        }
    },
    "required": ["mappings"],
}


class ASRSPrototypeRetriever:
    """
    Retrieves Top-K candidate ASRS DAG nodes for any free-text phrase using:
      1) Logistic TF-IDF label scorers trained strictly on ASRS_train narratives (zero leakage),
      2) Lexical TF-IDF cosine similarity against the node names + top characteristic domain terms
         extracted from ASRS_train.
    """

    def __init__(self, nodes: List[str]):
        self.nodes = list(nodes)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=12000,
            stop_words="english",
            sublinear_tf=True,
        )
        self.label_clfs: Dict[str, LogisticRegression] = {}
        self.node_keywords: Dict[str, List[str]] = {}
        self.name_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.name_mat = None

    def fit(self, df_train: pd.DataFrame) -> "ASRSPrototypeRetriever":
        texts = df_train["Narrative"].fillna("").astype(str).tolist()
        X_tfidf = self.vectorizer.fit_transform(texts)
        vocab = np.array(self.vectorizer.get_feature_names_out())

        # Fit lightweight L2 LogisticRegression per node on ASRS_train narratives
        # and extract top discriminative domain keywords per node
        node_desc_docs = []
        for n in self.nodes:
            y = df_train[n].to_numpy(dtype=int)
            if len(np.unique(y)) == 2:
                clf = LogisticRegression(C=2.0, max_iter=300, class_weight="balanced", solver="lbfgs")
                clf.fit(X_tfidf, y)
                self.label_clfs[n] = clf
                top_idx = np.argsort(-clf.coef_[0])[:10]
                kws = [str(vocab[i]) for i in top_idx if clf.coef_[0][i] > 0.3]
                self.node_keywords[n] = kws
            else:
                self.label_clfs[n] = None
                self.node_keywords[n] = []
            # Clean node name + top training keywords as lexical profile
            clean_name = n.replace(".", " ").replace("/", " ").replace("-", " ")
            node_desc_docs.append(f"{clean_name} {clean_name} " + " ".join(self.node_keywords[n]))

        self.name_mat = self.name_vec.fit_transform(node_desc_docs)
        return self

    def retrieve_candidates(
        self,
        phrase: str,
        quote: str = "",
        top_k: int = 8,
        prefer_tiers: Tuple[int, ...] = (0, 1, 2, 3),
    ) -> List[Tuple[str, float]]:
        """Return top-K (node_name, score) candidates for a phrase + quote."""
        query_phrase = phrase.strip()
        query_full = f"{query_phrase}. {quote.strip()}" if quote else query_phrase

        # 1. Lexical similarity to node name + learned domain keywords (weighted heavily on the phrase itself)
        q_lex_p = self.name_vec.transform([query_phrase])
        q_lex_f = self.name_vec.transform([query_full])
        sim_lex = 0.75 * cosine_similarity(q_lex_p, self.name_mat).ravel() + 0.25 * cosine_similarity(q_lex_f, self.name_mat).ravel()

        # 2. Supervised ASRS_train narrative classifier score on the phrase + quote
        q_tf_p = self.vectorizer.transform([query_phrase])
        q_tf_f = self.vectorizer.transform([query_full])
        clf_scores = np.zeros(len(self.nodes), dtype=np.float64)
        for i, n in enumerate(self.nodes):
            clf = self.label_clfs[n]
            if clf is not None:
                # Use decision margin / probability shifted relative to neutral 0.5
                p_p = float(clf.predict_proba(q_tf_p)[0, 1])
                p_f = float(clf.predict_proba(q_tf_f)[0, 1])
                clf_scores[i] = 0.65 * p_p + 0.35 * p_f

        # Combined rank score (preferring safety-relevant tiers 1-3 slightly over background metadata when tied)
        tier_prior = np.array([1.0 if get_tier(n) in prefer_tiers else 0.7 for n in self.nodes])
        # Slight boost for Tier 1-3 (problems, anomalies, results) over crew qualifications/operator
        non_meta = np.array(
            [
                0.75
                if get_macro_group(n) in ("Qualification", "Aircraft Operator", "Mission", "Function")
                else 1.0
                for n in self.nodes
            ]
        )
        combined = (0.55 * sim_lex + 0.45 * clf_scores) * tier_prior * non_meta
        top_idx = np.argsort(-combined)[:top_k]
        return [(self.nodes[i], round(float(combined[i]), 4)) for i in top_idx]


def ground_claims_with_retriever(
    claims: List[Dict[str, Any]],
    narrative: str,
    retriever: ASRSPrototypeRetriever,
    model: str = DEFAULT_MODEL,
    top_k: int = 8,
    min_confidence: str = "medium",
    temperature: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Step 2 (v2): Retrieve Top-K ASRS candidates per unique phrase from ASRS_train prototypes,
    then run ONE compact zero-shot LLM reranking call to pick the best exact node (or NONE).
    """
    t0 = time.time()
    if not claims:
        return {
            "elapsed_sec": 0.0,
            "phrase_mappings": {},
            "mapped_claims": [],
            "nodes": [],
            "edges": [],
            "n_unique_phrases": 0,
            "n_phrases_mapped": 0,
            "n_claims_total": 0,
            "n_claims_mapped_edges": 0,
            "n_claims_self_loop": 0,
            "n_claims_unmapped": 0,
            "n_invalid_node_names": 0,
        }

    # Collect unique phrases + whether they appear as cause, effect, or both
    phrase_info: Dict[str, Dict[str, Any]] = {}
    for c in claims:
        q = c.get("evidence_quote", "")
        for role, key in (("cause", "cause_phrase"), ("effect", "effect_phrase")):
            p = c[key].strip()
            if not p:
                continue
            if p not in phrase_info:
                phrase_info[p] = {"quote": q, "roles": set()}
            phrase_info[p]["roles"].add(role)

    unique_phrases = list(phrase_info.keys())
    valid_per_id: Dict[int, set] = {}
    prompt_blocks = []
    candidates_debug = {}

    for idx, p in enumerate(unique_phrases, start=1):
        roles = phrase_info[p]["roles"]
        # Role-aware tier preference (causes usually Tier 0-2, effects usually Tier 1-3)
        pref = (0, 1, 2) if roles == {"cause"} else ((1, 2, 3) if roles == {"effect"} else (0, 1, 2, 3))
        cands = retriever.retrieve_candidates(p, phrase_info[p]["quote"], top_k=top_k, prefer_tiers=pref)
        cand_names = [c[0] for c in cands]
        valid_per_id[idx] = {n.lower(): n for n in cand_names}
        candidates_debug[p] = cands
        cand_lines = "\n".join(f"    - {n}" for n in cand_names)
        prompt_blocks.append(
            f'[{idx}] Phrase: "{p}"\n'
            f'    Quote: "{phrase_info[p]["quote"][:140]}"\n'
            f"    Candidates (choose ONE exact string or \"NONE\"):\n{cand_lines}"
        )

    user_prompt = (
        f"Map each numbered phrase below to the SINGLE best candidate ASRS node from its candidate list, or \"NONE\".\n\n"
        + "\n\n".join(prompt_blocks)
    )

    raw = call_ollama_structured(
        system_prompt=STEP2_RERANK_SYSTEM,
        user_prompt=user_prompt,
        json_schema=STEP2_RERANK_SCHEMA,
        model=model,
        temperature=temperature,
        think=False,
        num_ctx=6144,
        seed=seed,
    )

    all_nodes_lookup = {n.lower(): n for n in retriever.nodes}
    allowed_conf = {"high"} if min_confidence == "high" else {"high", "medium"}
    phrase_mappings: Dict[str, Dict[str, Any]] = {}
    n_invalid = 0

    for item in raw.get("mappings", []):
        pid = int(item.get("id", -1))
        if pid < 1 or pid > len(unique_phrases):
            continue
        p = unique_phrases[pid - 1]
        cand = item.get("matched_node", "NONE").strip()
        conf = item.get("confidence", "low").strip().lower()
        if cand.upper() == "NONE" or cand == "":
            resolved = "NONE"
        elif cand.lower() in all_nodes_lookup:
            resolved = all_nodes_lookup[cand.lower()]
        else:
            resolved = "NONE"
            n_invalid += 1
        phrase_mappings[p] = {
            "matched_node": resolved,
            "confidence": conf,
            "top_candidates": [c[0] for c in candidates_debug[p][:4]],
        }

    G_e = nx.DiGraph()
    n_mapped_edges = 0
    n_self_loop = 0
    n_unmapped = 0
    mapped_claims = []
    seen_edges = set()

    for c in claims:
        cp = c["cause_phrase"].strip()
        ep = c["effect_phrase"].strip()
        cm = phrase_mappings.get(cp, {"matched_node": "NONE", "confidence": "low"})
        em = phrase_mappings.get(ep, {"matched_node": "NONE", "confidence": "low"})
        u = cm["matched_node"] if cm["confidence"] in allowed_conf else "NONE"
        v = em["matched_node"] if em["confidence"] in allowed_conf else "NONE"

        if u == "NONE" or v == "NONE":
            status = "unmapped"
            n_unmapped += 1
        elif u == v:
            status = "self_loop"
            n_self_loop += 1
            G_e.add_node(u)
        else:
            status = "mapped_edge"
            if (u, v) not in seen_edges:
                seen_edges.add((u, v))
                n_mapped_edges += 1
                G_e.add_edge(u, v, cause_phrase=cp, effect_phrase=ep)
        mapped_claims.append({"cause_phrase": cp, "effect_phrase": ep, "u": u, "v": v, "status": status})

    mapped_ok = [
        m["matched_node"]
        for m in phrase_mappings.values()
        if m["matched_node"] != "NONE" and m["confidence"] in allowed_conf
    ]
    for n_ok in mapped_ok:
        G_e.add_node(n_ok)

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "phrase_mappings": phrase_mappings,
        "mapped_claims": mapped_claims,
        "n_unique_phrases": len(unique_phrases),
        "n_phrases_mapped": len(mapped_ok),
        "n_claims_total": len(claims),
        "n_claims_mapped_edges": n_mapped_edges,
        "n_claims_self_loop": n_self_loop,
        "n_claims_unmapped": n_unmapped,
        "n_invalid_node_names": n_invalid,
        "nodes": sorted(G_e.nodes()),
        "edges": [(u, v) for u, v in G_e.edges()],
    }


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    G_M = nx.read_gml(DAG_PATH)
    nodes = list(G_M.nodes())
    df_train = pd.read_csv(TRAIN_PATH)
    df_test = pd.read_csv("../../data/datasets/ASRS_test.csv")
    res_cols = [c for c in df_test.columns if c.startswith("Result.")]
    df_op = df_test[df_test[res_cols].sum(axis=1) > 0].sample(n=6, random_state=42).reset_index(drop=True)

    t0 = time.time()
    retriever = ASRSPrototypeRetriever(nodes).fit(df_train)
    print(f"Fitted ASRSPrototypeRetriever on ASRS_train ({len(df_train)} reports, {len(nodes)} nodes) in {time.time()-t0:.2f}s")

    with open("./outputs/step1_pilot/step1_pilot_v1_1_think_off.json", "r", encoding="utf-8") as f:
        step1_data = json.load(f)

    precs, precs_t13, all_out = [], [], []
    tier13 = {n for n in nodes if get_tier(n) >= 1}

    for item in step1_data:
        idx = item["sample_idx"]
        row = df_op.iloc[idx]
        gt = {c for c in nodes if row[c] == 1}
        gt13 = gt & tier13

        res = ground_claims_with_retriever(item["claims"], item["narrative"], retriever, model=DEFAULT_MODEL, top_k=8)
        ext = set(res["nodes"])
        ext13 = ext & tier13
        p = len(ext & gt) / len(ext) if ext else 0.0
        p13 = len(ext13 & gt13) / len(ext13) if ext13 else 0.0
        if ext:
            precs.append(p)
        if ext13:
            precs_t13.append(p13)

        print(f"\n================ SAMPLE {idx} (Step 2v2 time={res['elapsed_sec']}s) ================")
        print(
            f"  Phrases mapped={res['n_phrases_mapped']}/{res['n_unique_phrases']} | "
            f"Edges={res['n_claims_mapped_edges']}, SelfLoop={res['n_claims_self_loop']}, Unmapped={res['n_claims_unmapped']} | "
            f"Entity Precision All={p:.3f} ({len(ext&gt)}/{len(ext)}), T1-T3={p13:.3f} ({len(ext13&gt13)}/{len(ext13)})"
        )
        for ph, m in res["phrase_mappings"].items():
            tag = "IN_GT" if m["matched_node"] in gt else ("-" if m["matched_node"] == "NONE" else "not_in_GT")
            print(f'    "{ph}" -> {m["matched_node"]} [{m["confidence"]}] ({tag})')
        for u, v in res["edges"]:
            rel = (
                "DIRECT"
                if G_M.has_edge(u, v)
                else ("PATH_FWD" if nx.has_path(G_M, u, v) else ("INVERTED" if nx.has_path(G_M, v, u) else "ABSENT"))
            )
            print(f"    EDGE [{rel:<8}] {u}  -->  {v}")
        all_out.append({"sample_idx": idx, "p_all": p, "p_t13": p13, **res})

    print(
        f"\n=== STEP 2 (v2 PROTOTYPE-GUIDED) SUMMARY (6 samples) ===\n"
        f"  Mean Entity Precision All : {np.mean(precs) if precs else 0:.3f} (old pipeline=0.450, blind Step2=0.333, v2-all165=0.243)\n"
        f"  Mean Entity Precision T1-3: {np.mean(precs_t13) if precs_t13 else 0:.3f}\n"
        f"  Total mapped edges: {sum(len(x['edges']) for x in all_out)} (mean={np.mean([len(x['edges']) for x in all_out]):.2f}/report, zero-edge={sum(len(x['edges'])==0 for x in all_out)}/6)"
    )
    os.makedirs("./outputs/step2_v2_pilot", exist_ok=True)
    with open("./outputs/step2_v2_pilot/step2_v2_pilot_qwen3_4b.json", "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)


if __name__ == "__main__":
    main()
