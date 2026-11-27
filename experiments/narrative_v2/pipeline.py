"""
Point 4 — Unified 4-Step Narrative Pipeline v2 (Zero-Shot, Claim-First -> Prototype-Guided Grounding -> Path-Aware Scoring -> CCS Combination).

Addresses Reviewer 2.3 and Reviewer 3.5:
  - Step 1: Explicit causal claim extraction from free-text narratives (strict JSON Schema + verbatim quote verification, zero few-shot examples).
  - Step 2: ASRS_train prototype retrieval (zero leakage, cached) + focused Top-K zero-shot LLM grounding onto the 165 DAG nodes (with min-score guard against forced matches).
  - Step 3: Path-aware narrative compliance scoring `S_nar` comparing G_e against G_M:
      * Legacy edge-only wFDR (for direct ablation comparison)
      * New Path-Aware + Tier-Aware wFDR:
          - Correct (N_C): direct edge (u -> v) or directed causal path (u ~> v) in G_M
          - Inverted (N_I): reverse causal path (v ~> u) in G_M OR retro-temporal tier violation (tier(u) > tier(v)) [2x penalty]
          - Absent (N_A): causally disconnected pair in G_M [1x penalty]
      * Explicit, crash-free zero-denominator handling (E_e = empty -> alpha(e) = 0, clean fallback to S_str).
  - Step 4: Corrected CCS combination fixing legacy CCS.py:203 bug:
      CCS(e) = (1 - alpha(e)) * S_str(e) + alpha(e) * S_nar(e),
      with alpha(e) = min(N_e / N_ev, 0.5) if |E_e| > 0 and N_ev > 0 else 0.0,
      and Cross-Consistency reported cleanly as a separate metric.
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
from causal_tiers import get_macro_group, get_tier
from prototype_grounder import (
    ASRSPrototypeRetriever,
    DAG_PATH,
    STEP2_RERANK_SCHEMA,
    TRAIN_PATH,
)
from step1_claim_extraction import DEFAULT_MODEL, call_ollama_structured, extract_causal_claims

RETRIEVER_CACHE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "outputs/retriever_asrs_train.pkl")
)

STEP2_STRICT_SYSTEM = """You are an aviation safety taxonomy coder.
For each extracted phrase (with its narrative quote), you are given a SHORT list of candidate ASRS taxonomy nodes.

STRICT RULES:
1. Choose the SINGLE candidate node that genuinely captures the aviation safety meaning of the phrase at the ASRS taxonomy level.
2. You MUST return "NONE" if none of the candidates accurately represents the phrase (do NOT force an unrelated or contradictory category match).
3. Copy the chosen node name CHARACTER-FOR-CHARACTER from that phrase's candidate list (or "NONE").
4. Assign confidence: "high" (clear match), "medium" (reasonable taxonomic abstraction), or "low" (uncertain/weak).
5. Output ONLY valid JSON matching the schema."""


def load_or_fit_retriever(nodes: List[str], train_path: str = TRAIN_PATH) -> ASRSPrototypeRetriever:
    os.makedirs(os.path.dirname(RETRIEVER_CACHE), exist_ok=True)
    if os.path.exists(RETRIEVER_CACHE):
        with open(RETRIEVER_CACHE, "rb") as f:
            ret = pickle.load(f)
        if ret.nodes == list(nodes):
            return ret
    df_train = pd.read_csv(train_path)
    ret = ASRSPrototypeRetriever(nodes).fit(df_train)
    with open(RETRIEVER_CACHE, "wb") as f:
        pickle.dump(ret, f)
    return ret


def compute_train_supported_pairs(
    df_train: pd.DataFrame,
    nodes: List[str],
    min_cooc: int = 5,
    min_lift: float = 1.5,
    max_p: float = 0.01,
) -> Set[Tuple[str, str]]:
    """
    Identify valid-tier, cross-macro pairs (u, v) with statistically significant positive
    co-occurrence lift strictly on ASRS_train (one-sided Fisher exact test, zero test leakage).
    Used by `s_nar_mech_backed` as a lower-weight empirical backing tier (0.5) for genuinely
    valid aviation causal links that are too rare to survive DAGMA's global sparsity threshold.
    """
    X_tr = df_train[nodes].to_numpy(dtype=int)
    n_tr = len(X_tr)
    n_ones = X_tr.sum(axis=0)
    cooc = X_tr.T @ X_tr
    supported: Set[Tuple[str, str]] = set()
    for i, u in enumerate(nodes):
        tu, mu = get_tier(u), get_macro_group(u)
        if tu == 3:
            continue
        for j, v in enumerate(nodes):
            if i == j:
                continue
            tv, mv = get_tier(v), get_macro_group(v)
            if mu == mv or tu > tv:
                continue
            a = int(cooc[i, j])
            if a < min_cooc:
                continue
            lift = (a * n_tr) / max(1, int(n_ones[i]) * int(n_ones[j]))
            if lift >= min_lift:
                b = int(n_ones[i] - a)
                c = int(n_ones[j] - a)
                d = int(n_tr - a - b - c)
                _, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
                if pval < max_p:
                    supported.add((u, v))
    return supported


def run_step1_and_step2(
    narrative: str,
    retriever: ASRSPrototypeRetriever,
    model: str = DEFAULT_MODEL,
    top_k: int = 8,
    min_retriever_score: float = 0.22,
    min_confidence: str = "medium",
    temperature: float = 0.0,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Run Step 1 (explicit claim extraction) + Step 2 (prototype-guided grounding) end-to-end."""
    s1 = extract_causal_claims(narrative, model=model, temperature=temperature, think=False, seed=seed)
    claims = s1["claims"]

    if not claims:
        return {
            "step1": s1,
            "step2_elapsed_sec": 0.0,
            "phrase_mappings": {},
            "mapped_claims": [],
            "nodes": [],
            "edges": [],
            "n_unique_phrases": 0,
            "n_phrases_mapped": 0,
            "n_claims_mapped_edges": 0,
            "n_claims_self_loop": 0,
            "n_claims_unmapped": 0,
            "n_filtered_low_sim": 0,
            "n_invalid_node_names": 0,
        }

    # Gather unique phrases & roles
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
    prompt_blocks = []
    cand_scores_map: Dict[str, Dict[str, float]] = {}

    for idx, p in enumerate(unique_phrases, start=1):
        roles = phrase_info[p]["roles"]
        pref = (0, 1, 2) if roles == {"cause"} else ((1, 2, 3) if roles == {"effect"} else (0, 1, 2, 3))
        cands = retriever.retrieve_candidates(p, phrase_info[p]["quote"], top_k=top_k, prefer_tiers=pref)
        cand_scores_map[p] = {name: score for name, score in cands}
        cand_lines = "\n".join(f"    - {n}" for n, _ in cands)
        prompt_blocks.append(
            f'[{idx}] Phrase: "{p}"\n'
            f'    Quote: "{phrase_info[p]["quote"][:140]}"\n'
            f"    Candidates (choose ONE exact string or \"NONE\"):\n{cand_lines}"
        )

    user_prompt = (
        "Map each numbered phrase to the SINGLE best candidate ASRS node from its list, "
        'or "NONE" if no candidate accurately represents the phrase.\n\n'
        + "\n\n".join(prompt_blocks)
    )

    t2 = time.time()
    raw = call_ollama_structured(
        system_prompt=STEP2_STRICT_SYSTEM,
        user_prompt=user_prompt,
        json_schema=STEP2_RERANK_SCHEMA,
        model=model,
        temperature=temperature,
        think=False,
        num_ctx=6144,
        seed=seed,
    )
    t2_elapsed = round(time.time() - t2, 2)

    all_nodes_lookup = {n.lower(): n for n in retriever.nodes}
    allowed_conf = {"high"} if min_confidence == "high" else {"high", "medium"}
    phrase_mappings: Dict[str, Dict[str, Any]] = {}
    n_invalid = 0
    n_filtered_low_sim = 0

    for item in raw.get("mappings", []):
        pid = int(item.get("id", -1))
        if pid < 1 or pid > len(unique_phrases):
            continue
        p = unique_phrases[pid - 1]
        cand = item.get("matched_node", "NONE").strip()
        conf = item.get("confidence", "low").strip().lower()
        sim_score = 0.0
        if cand.upper() == "NONE" or cand == "":
            resolved = "NONE"
        elif cand.lower() in all_nodes_lookup:
            resolved = all_nodes_lookup[cand.lower()]
            sim_score = cand_scores_map[p].get(resolved, 0.0)
            # Guardrail against forced matches on unrelated phrases
            if sim_score < min_retriever_score and conf != "high":
                resolved = "NONE"
                n_filtered_low_sim += 1
        else:
            resolved = "NONE"
            n_invalid += 1

        phrase_mappings[p] = {
            "matched_node": resolved,
            "confidence": conf,
            "retriever_score": round(sim_score, 4),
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
        "step1": s1,
        "step2_elapsed_sec": t2_elapsed,
        "phrase_mappings": phrase_mappings,
        "mapped_claims": mapped_claims,
        "nodes": sorted(G_e.nodes()),
        "edges": [(u, v) for u, v in G_e.edges()],
        "n_unique_phrases": len(unique_phrases),
        "n_phrases_mapped": len(mapped_ok),
        "n_claims_mapped_edges": n_mapped_edges,
        "n_claims_self_loop": n_self_loop,
        "n_claims_unmapped": n_unmapped,
        "n_filtered_low_sim": n_filtered_low_sim,
        "n_invalid_node_names": n_invalid,
    }


# ---------------------------------------------------------------------------
# STEP 3: Bounded Path-Aware & Mechanism-Backed Narrative Scoring (with explicit zero-denom rules)
# ---------------------------------------------------------------------------
def score_narrative_edges(
    edges: List[Tuple[str, str]],
    G_M: nx.DiGraph,
    train_supported_pairs: Optional[Set[Tuple[str, str]]] = None,
    path2_decay: float = 0.70,
    mech_weight: float = 0.50,
    filter_same_macro: bool = True,
) -> Dict[str, Any]:
    """
    Score extracted narrative edges E_e against the reference causal DAG G_M.

    Schema-consistent pre-filtering:
      Edges within the same ASRS macro-category (get_macro_group(u) == get_macro_group(v),
      e.g. Problem->Problem or Result->Result) are excluded by construction in G_M's Causal Tiers,
      so by default they are excluded as non-scorable refinements (tracked explicitly in
      `n_excluded_same_macro`).

    Returns three side-by-side variants for ablation:
      1. `s_nar_edge_legacy`: direct-edge-only (L=1) 1 - wFDR.
      2. `s_nar_path2`:       bounded causal-path (L<=2, decay=0.70) 1 - wFDR on pure G_M:
                                * L=1 direct edge in G_M -> +1.0 (N_C)
                                * L=2 mediated chain in G_M -> +0.70 (N_C), avoiding transitive-closure saturation on random pairs
                                * reverse L<=2 path in G_M OR Result->Non-Result (Tier 3 -> Tier <3) -> 2x penalty (N_I)
                                * otherwise -> 1x penalty (N_A)
      3. `s_nar_mech_backed`: same as `s_nar_path2`, plus lower-weight (+0.50) empirical support
                              for valid-tier pairs backed by positive Fisher-significant lift strictly on ASRS_train
                              (compensates for DAGMA's global sparsity threshold on rare genuine causal links).

    Explicit zero-denominator rule (addresses R3.5):
      If no scorable edges remain, all scores are returned as None and `has_valid_edges=False`,
      so Step 4 cleanly sets alpha(e) = 0 (falling back to S_str without crashing or injecting 0).
    """
    n_raw = len(edges)
    scorable: List[Tuple[str, str]] = []
    n_excl_same_macro = 0
    n_excl_not_in_gm = 0

    for u, v in edges:
        if u not in G_M or v not in G_M:
            n_excl_not_in_gm += 1
            continue
        if filter_same_macro and get_macro_group(u) == get_macro_group(v):
            n_excl_same_macro += 1
            continue
        scorable.append((u, v))

    if not scorable:
        return {
            "has_valid_edges": False,
            "n_edges_raw": n_raw,
            "n_edges": 0,
            "n_excluded_same_macro": n_excl_same_macro,
            "n_excluded_not_in_gm": n_excl_not_in_gm,
            "s_nar_edge_legacy": None,
            "s_nar_path2": None,
            "s_nar_mech_backed": None,
            "legacy_nc": 0,
            "legacy_ni": 0,
            "legacy_na": 0,
            "path2_nc_direct": 0,
            "path2_nc_len2": 0,
            "path2_ni_dag": 0,
            "path2_ni_tier": 0,
            "path2_na": 0,
            "mech_nc_train_backed": 0,
            "edge_classifications": [],
        }

    leg_nc = leg_ni = leg_na = 0
    p2_dir = p2_len2 = p2_ni_dag = p2_ni_tier = p2_na = 0
    p2_nc_w = 0.0

    mb_nc_w = 0.0
    mb_train_backed = 0
    mb_ni = 0
    mb_na = 0

    edge_details = []
    train_pairs = train_supported_pairs if train_supported_pairs is not None else set()

    for u, v in scorable:
        # Legacy L=1
        if G_M.has_edge(u, v):
            leg_nc += 1
        elif G_M.has_edge(v, u):
            leg_ni += 1
        else:
            leg_na += 1

        sp = nx.shortest_path_length(G_M, u, v) if nx.has_path(G_M, u, v) else 99
        rsp = nx.shortest_path_length(G_M, v, u) if nx.has_path(G_M, v, u) else 99
        is_result_out = (get_tier(u) == 3) and (get_tier(v) < 3)

        # Bounded path2 (pure G_M)
        if sp == 1:
            p2_dir += 1
            p2_nc_w += 1.0
            cls_p2 = "direct_correct"
        elif sp == 2:
            p2_len2 += 1
            p2_nc_w += path2_decay
            cls_p2 = "path2_correct"
        elif rsp <= 2:
            p2_ni_dag += 1
            cls_p2 = f"inverted_dag_path(len={rsp})"
        elif is_result_out:
            p2_ni_tier += 1
            cls_p2 = "inverted_result_source"
        else:
            p2_na += 1
            cls_p2 = "absent"

        # Mechanism-backed (L<=2 in G_M + ASRS_train Fisher support for valid-tier pairs)
        if sp == 1:
            mb_nc_w += 1.0
            cls_mb = "direct_correct"
        elif sp == 2:
            mb_nc_w += path2_decay
            cls_mb = "path2_correct"
        elif (u, v) in train_pairs:
            mb_nc_w += mech_weight
            mb_train_backed += 1
            cls_mb = "train_supported"
        elif rsp <= 2:
            mb_ni += 1
            cls_mb = f"inverted_dag_path(len={rsp})"
        elif is_result_out:
            mb_ni += 1
            cls_mb = "inverted_result_source"
        else:
            mb_na += 1
            cls_mb = "absent"

        edge_details.append(
            {
                "source": u,
                "target": v,
                "tier_u": get_tier(u),
                "tier_v": get_tier(v),
                "classification_path2": cls_p2,
                "classification_mech": cls_mb,
            }
        )

    leg_denom = 2 * leg_ni + leg_na + leg_nc
    s_leg = (1.0 - (2 * leg_ni + leg_na) / leg_denom) if leg_denom > 0 else None

    p2_ni = p2_ni_dag + p2_ni_tier
    p2_denom = 2 * p2_ni + p2_na + p2_nc_w
    s_p2 = (1.0 - (2 * p2_ni + p2_na) / p2_denom) if p2_denom > 0 else None

    mb_denom = 2 * mb_ni + mb_na + mb_nc_w
    s_mb = (1.0 - (2 * mb_ni + mb_na) / mb_denom) if mb_denom > 0 else None

    return {
        "has_valid_edges": True,
        "n_edges_raw": n_raw,
        "n_edges": len(scorable),
        "n_excluded_same_macro": n_excl_same_macro,
        "n_excluded_not_in_gm": n_excl_not_in_gm,
        "s_nar_edge_legacy": round(float(s_leg), 4) if s_leg is not None else None,
        "s_nar_path2": round(float(s_p2), 4) if s_p2 is not None else None,
        "s_nar_mech_backed": round(float(s_mb), 4) if s_mb is not None else None,
        "legacy_nc": leg_nc,
        "legacy_ni": leg_ni,
        "legacy_na": leg_na,
        "path2_nc_direct": p2_dir,
        "path2_nc_len2": p2_len2,
        "path2_ni_dag": p2_ni_dag,
        "path2_ni_tier": p2_ni_tier,
        "path2_na": p2_na,
        "mech_nc_train_backed": mb_train_backed,
        "edge_classifications": edge_details,
    }


# ---------------------------------------------------------------------------
# STEP 4: Corrected CCS Combination (fixes legacy CCS.py:203 bug + edge cases)
# ---------------------------------------------------------------------------
def compute_cross_consistency(extracted_nodes: List[str], event_row: Dict[str, Any]) -> Tuple[Optional[float], int, int]:
    """
    Separate cross-consistency metric: fraction of narrative-extracted nodes
    that are also active (== 1) in the structured event representation.
    Returns (None, 0, 0) when no entities were extracted (explicit zero-denom rule).
    """
    if not extracted_nodes:
        return None, 0, 0
    matched = sum(1 for n in extracted_nodes if str(event_row.get(n, 0)) == "1")
    return round(matched / len(extracted_nodes), 4), matched, len(extracted_nodes)


def combine_ccs(
    s_str: float,
    s_nar: Optional[float],
    n_extracted_entities: int,
    n_active_structured_vars: int,
    max_alpha: float = 0.5,
) -> Dict[str, Any]:
    """
    Combine S_str and S_nar via Eq. (9)-(10) with explicit zero-denominator rules:
      - If s_nar is None (no narrative edges extracted) or n_active_structured_vars == 0:
          alpha = 0.0  =>  CCS = S_str  (clean fallback, never crashes or injects spurious 0)
      - Otherwise:
          alpha = min(n_extracted_entities / n_active_structured_vars, max_alpha)
          CCS   = (1 - alpha) * S_str + alpha * S_nar
    """
    if s_nar is None or n_active_structured_vars <= 0 or n_extracted_entities <= 0:
        alpha = 0.0
        ccs = float(s_str)
        fallback = True
    else:
        alpha = min(float(n_extracted_entities) / float(n_active_structured_vars), max_alpha)
        ccs = (1.0 - alpha) * float(s_str) + alpha * float(s_nar)
        fallback = False
    return {
        "ccs": round(ccs, 4),
        "alpha": round(alpha, 4),
        "used_fallback_str_only": fallback,
    }
