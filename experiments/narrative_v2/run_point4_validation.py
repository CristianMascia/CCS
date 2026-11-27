"""
Point 4 — Comprehensive Validation Suite for Narrative Pipeline v2 (addresses R2.3, R3.5).

Runs 5 rigorous validation studies on ASRS_test (using qwen3:4b via local Ollama +
ASRS_train-fitted prototype retriever + DAGMA-Linear+Bias DAG G_M):
  1. Entity Grounding Validation (N=40 real ASRS_test reports):
       Precision, Recall, F1 (all 165 vars & Tier 1-3 vars), quote verification rate,
       coverage (% reports with >=1 grounded edge), invalid node names.
  2. Narrative Discriminative Power (Step 3 — Legacy L=1 vs Bounded Path L<=2 vs Mech-Backed):
       - Real ASRS_test narratives (N=40) vs Random cross-macro graphs (N=40)
       - Real vs Graph-Inverted (all edges & Result-directed Tier-3 boundary subset)
       - Tier-Boundary Directional Accuracy diagnostic (Into-Result vs Tier 1<->2 vs Tier 0<->1-3)
       - End-to-End Controlled Text-Inverted narratives (N=12): explicit Result->Cause
         inverted narratives with the SAME structured event factors (S_str identical ->
         isolates the unique value of S_nar!).
  3. LLM Extractor Stability / Variance Study (R2.3):
       6 real reports x 3 repeated runs at T=0.0 (deterministic check, seeds 100-102)
       and T=0.3 (stochastic check, seeds 100-102): reports std(S_nar), pairwise node Jaccard,
       and pairwise edge Jaccard.
  4. End-to-End Step 4 CCS Combination (fixes legacy CCS.py:203 bug):
       Evaluates S_str (Point 3 winner: tiered_chain_geom + nominal), S_nar (mech_backed & path2),
       Cross-Consistency (reported separately), and combined CCS across Real, Random,
       HardNeg_ResultSwap, and HardNeg_InvertedStory (controlled Result->Cause text inversion).
  5. Qualitative Walkthrough Export (R3.5):
       Exports concrete annotated examples illustrating direct, path-2, train-backed,
       inverted, and absent edges and their exact impact on S_nar and CCS.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ranksums
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../ccs_formulation")))
from causal_tiers import get_macro_group, get_tier, load_asrs_splits
from ccs_variants import BootstrapSCMEnsemble, build_nominal_event_vector
from pipeline import (
    DAG_PATH,
    combine_ccs,
    compute_cross_consistency,
    compute_train_supported_pairs,
    load_or_fit_retriever,
    run_step1_and_step2,
    score_narrative_edges,
)
from step1_claim_extraction import DEFAULT_MODEL, call_ollama_structured

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs/point4_validation"
os.makedirs(OUT_DIR, exist_ok=True)

N_REAL = 40
N_CTRL_TEXT_INV = 12
N_STABILITY = 6
SEED = 42


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def sep_metrics(pos: List[float], neg: List[float]) -> Dict[str, Any]:
    p_arr = np.array([v for v in pos if v is not None], dtype=float)
    n_arr = np.array([v for v in neg if v is not None], dtype=float)
    if len(p_arr) < 2 or len(n_arr) < 2:
        return {"auroc": None, "cliffs_delta": None, "p_value": None, "pos_mean": None, "neg_mean": None}
    y_true = np.concatenate([np.ones(len(p_arr)), np.zeros(len(n_arr))])
    y_score = np.concatenate([p_arr, n_arr])
    return {
        "n_pos": int(len(p_arr)),
        "n_neg": int(len(n_arr)),
        "pos_mean": round(float(p_arr.mean()), 4),
        "pos_std": round(float(p_arr.std()), 4),
        "neg_mean": round(float(n_arr.mean()), 4),
        "neg_std": round(float(n_arr.std()), 4),
        "auroc": round(float(roc_auc_score(y_true, y_score)), 4),
        "cliffs_delta": round(cliffs_delta(p_arr, n_arr), 4),
        "p_value": float(ranksums(p_arr, n_arr).pvalue),
    }


def generate_controlled_inverted_narrative(
    active_results: List[str],
    active_anomalies: List[str],
    active_problems: List[str],
    model: str = DEFAULT_MODEL,
    seed: int = 42,
) -> str:
    """
    Generate an explicit causally-inverted hard-negative narrative strictly from the SAME
    structured event factors, stating that the operational Result(s) CAUSED the Anomaly/Problem(s).
    Zero few-shot examples in prompt.
    """
    def _clean(col: str) -> str:
        return col.replace("Result.", "").replace("Anomaly.", "").replace("Problem.", "").replace("Human Factors.", "").replace(".", " - ")

    res_txt = "; ".join(_clean(c) for c in active_results[:2])
    anom_txt = "; ".join(_clean(c) for c in (active_anomalies[:2] + active_problems[:1]))
    sys_p = (
        "You are generating synthetic causal-inversion test cases for an aviation safety consistency benchmark. "
        "Write a concise 2-to-3 sentence incident narrative that explicitly states that the listed operational outcomes "
        "were the direct CAUSE that triggered the listed anomalies or equipment/human problems. "
        "State the inverted causal direction unmistakably using direct active voice. "
        "Output ONLY JSON matching the schema."
    )
    user_p = (
        f"Operational outcome(s) that MUST be narrated as the CAUSE: {res_txt}\n"
        f"Anomaly/problem(s) that MUST be narrated as the EFFECT caused by the outcome: {anom_txt}\n"
        "Write the 2-to-3 sentence inverted incident narrative."
    )
    schema = {
        "type": "object",
        "properties": {"inverted_narrative": {"type": "string"}},
        "required": ["inverted_narrative"],
    }
    res = call_ollama_structured(sys_p, user_p, schema, model=model, temperature=0.1, think=False, seed=seed)
    return res.get("inverted_narrative", "")


def compute_tier_boundary_diagnostics(real_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Break down extracted edge directionality across Causal Tier boundaries."""
    stats = {
        "into_vs_out_of_result": {"forward_to_T3": 0, "backward_from_T3": 0},
        "tier1_vs_tier2": {"T1_to_T2": 0, "T2_to_T1": 0},
        "tier0_vs_tier123": {"T0_to_T123": 0, "T123_to_T0": 0},
        "same_macro_excluded": 0,
        "total_raw_edges": 0,
    }
    for r in real_records:
        for u, v in r["extraction"]["edges"]:
            stats["total_raw_edges"] += 1
            if get_macro_group(u) == get_macro_group(v):
                stats["same_macro_excluded"] += 1
                continue
            tu, tv = get_tier(u), get_tier(v)
            if tv == 3 and tu < 3:
                stats["into_vs_out_of_result"]["forward_to_T3"] += 1
            elif tu == 3 and tv < 3:
                stats["into_vs_out_of_result"]["backward_from_T3"] += 1
            elif tu == 1 and tv == 2:
                stats["tier1_vs_tier2"]["T1_to_T2"] += 1
            elif tu == 2 and tv == 1:
                stats["tier1_vs_tier2"]["T2_to_T1"] += 1
            elif tu == 0 and tv > 0:
                stats["tier0_vs_tier123"]["T0_to_T123"] += 1
            elif tu > 0 and tv == 0:
                stats["tier0_vs_tier123"]["T123_to_T0"] += 1

    r_f = stats["into_vs_out_of_result"]["forward_to_T3"]
    r_b = stats["into_vs_out_of_result"]["backward_from_T3"]
    stats["into_vs_out_of_result"]["forward_pct"] = round(100.0 * r_f / max(1, r_f + r_b), 1)

    t12_f = stats["tier1_vs_tier2"]["T1_to_T2"]
    t12_b = stats["tier1_vs_tier2"]["T2_to_T1"]
    stats["tier1_vs_tier2"]["forward_pct"] = round(100.0 * t12_f / max(1, t12_f + t12_b), 1)

    t0_f = stats["tier0_vs_tier123"]["T0_to_T123"]
    t0_b = stats["tier0_vs_tier123"]["T123_to_T0"]
    stats["tier0_vs_tier123"]["forward_pct"] = round(100.0 * t0_f / max(1, t0_f + t0_b), 1)
    return stats


def main():
    t0 = time.time()
    G_M = nx.read_gml(DAG_PATH)
    nodes = list(G_M.nodes())
    tier13 = {n for n in nodes if get_tier(n) >= 1}

    df_train_full = pd.read_csv("../../data/datasets/ASRS_train.csv")
    df_test_full = pd.read_csv("../../data/datasets/ASRS_test.csv")
    res_cols = [c for c in nodes if c.startswith("Result.")]
    anom_cols = [c for c in nodes if c.startswith("Anomaly.")]
    prob_cols = [c for c in nodes if c.startswith("Problem.") or c.startswith("Human Factors.")]

    print("Loading/fitting ASRSPrototypeRetriever and ASRS_train Fisher-supported pairs...")
    retriever = load_or_fit_retriever(nodes)
    train_supported = compute_train_supported_pairs(df_train_full, nodes, min_cooc=5, min_lift=1.5, max_p=0.01)
    print(f"  Train-supported valid-tier pairs (lift>=1.5, Fisher p<0.01): {len(train_supported)}")

    df_op = df_test_full[df_test_full[res_cols].sum(axis=1) > 0].sample(n=N_REAL, random_state=SEED).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1. Study 1: Extract (or load cached) Narrative Graphs on N=40 Real ASRS_test Reports
    # ------------------------------------------------------------------
    real_cache_path = os.path.join(OUT_DIR, "real_40_extractions.json")
    if os.path.exists(real_cache_path):
        with open(real_cache_path, "r", encoding="utf-8") as f:
            real_records = json.load(f)
        print(f"Loaded {len(real_records)} cached real extractions; recomputing upgraded Step 3 scores...")
    else:
        real_records = []

    done_ids = {r["eval_idx"] for r in real_records}
    for idx in range(N_REAL):
        if idx in done_ids:
            continue
        row = df_op.iloc[idx]
        narr = str(row["Narrative"])
        gt_all = {c for c in nodes if row[c] == 1}
        gt_t13 = gt_all & tier13

        ext_res = run_step1_and_step2(narr, retriever, model=DEFAULT_MODEL, temperature=0.0, seed=42)
        cc_score, _, _ = compute_cross_consistency(ext_res["nodes"], row.to_dict())

        ext_all = set(ext_res["nodes"])
        ext_t13 = ext_all & tier13
        tp = len(ext_all & gt_all)
        p_all = tp / len(ext_all) if ext_all else 0.0
        r_all = tp / len(gt_all) if gt_all else 0.0
        f1_all = 2 * p_all * r_all / (p_all + r_all) if (p_all + r_all) > 0 else 0.0

        tp13 = len(ext_t13 & gt_t13)
        p13 = tp13 / len(ext_t13) if ext_t13 else 0.0
        r13 = tp13 / len(gt_t13) if gt_t13 else 0.0
        f1_13 = 2 * p13 * r13 / (p13 + r13) if (p13 + r13) > 0 else 0.0

        real_records.append(
            {
                "eval_idx": idx,
                "n_active_struct": int(len(gt_all)),
                "entity_p_all": round(p_all, 4),
                "entity_r_all": round(r_all, 4),
                "entity_f1_all": round(f1_all, 4),
                "entity_p_t13": round(p13, 4),
                "entity_r_t13": round(r13, 4),
                "entity_f1_t13": round(f1_13, 4),
                "cross_consistency": cc_score,
                "extraction": ext_res,
            }
        )

    real_records.sort(key=lambda r: r["eval_idx"])
    # Recompute upgraded Step 3 scoring for all 40 records
    for r in real_records:
        r["scoring"] = score_narrative_edges(r["extraction"]["edges"], G_M, train_supported_pairs=train_supported)
    with open(real_cache_path, "w", encoding="utf-8") as f:
        json.dump(real_records, f, indent=2)

    with_raw_edges = [r for r in real_records if len(r["extraction"]["edges"]) > 0]
    with_scorable_edges = [r for r in real_records if r["scoring"]["has_valid_edges"]]
    study1_summary = {
        "n_reports": N_REAL,
        "model": DEFAULT_MODEL,
        "pct_reports_with_claims": round(100.0 * sum(1 for r in real_records if r["extraction"]["step1"]["n_claims"] > 0) / N_REAL, 1),
        "pct_reports_with_grounded_edges_raw": round(100.0 * len(with_raw_edges) / N_REAL, 1),
        "pct_reports_with_scorable_cross_macro_edges": round(100.0 * len(with_scorable_edges) / N_REAL, 1),
        "quote_verification_rate_pct": round(
            100.0
            * sum(r["extraction"]["step1"]["n_verified"] for r in real_records)
            / max(1, sum(r["extraction"]["step1"]["n_claims"] for r in real_records)),
            1,
        ),
        "mean_nodes_extracted": round(float(np.mean([len(r["extraction"]["nodes"]) for r in real_records])), 2),
        "mean_edges_extracted_raw": round(float(np.mean([len(r["extraction"]["edges"]) for r in real_records])), 2),
        "mean_edges_scorable_cross_macro": round(float(np.mean([r["scoring"]["n_edges"] for r in real_records])), 2),
        "total_invalid_node_names": int(sum(r["extraction"]["n_invalid_node_names"] for r in real_records)),
        "entity_precision_all_mean": round(float(np.mean([r["entity_p_all"] for r in real_records if r["extraction"]["nodes"]])), 4),
        "entity_recall_all_mean": round(float(np.mean([r["entity_r_all"] for r in real_records])), 4),
        "entity_f1_all_mean": round(float(np.mean([r["entity_f1_all"] for r in real_records])), 4),
        "entity_precision_t13_mean": round(float(np.mean([r["entity_p_t13"] for r in real_records if any(get_tier(n) >= 1 for n in r["extraction"]["nodes"])])), 4),
        "entity_recall_t13_mean": round(float(np.mean([r["entity_r_t13"] for r in real_records])), 4),
        "entity_f1_t13_mean": round(float(np.mean([r["entity_f1_t13"] for r in real_records])), 4),
        "mean_cross_consistency": round(float(np.mean([r["cross_consistency"] for r in real_records if r["cross_consistency"] is not None])), 4),
    }
    print("\n=== STUDY 1 SUMMARY (Entity Grounding & Extraction Quality) ===")
    print(json.dumps(study1_summary, indent=2))

    tier_diag = compute_tier_boundary_diagnostics(real_records)
    print("\n=== TIER-BOUNDARY DIRECTIONAL DIAGNOSTIC (40 Real Reports, qwen3:4b) ===")
    print(json.dumps(tier_diag, indent=2))

    # ------------------------------------------------------------------
    # 2. Study 2: Narrative Scoring Comparison (Legacy L=1 vs Path2 L<=2 vs Mech-Backed)
    # ------------------------------------------------------------------
    print("\n=== STUDY 2: Narrative Discriminative Power (Step 3) ===")
    rng = np.random.default_rng(SEED)

    # 2a. Random cross-macro narrative graphs matching each real report's scorable edge count
    rand_scores = []
    for r in real_records:
        k_edges = max(1, r["scoring"]["n_edges"])
        k_nodes = max(3, len(r["extraction"]["nodes"]))
        rand_nodes = list(rng.choice(nodes, size=min(k_nodes, len(nodes)), replace=False))
        pairs = [(u, v) for u in rand_nodes for v in rand_nodes if u != v and get_macro_group(u) != get_macro_group(v)]
        chosen_idx = rng.choice(len(pairs), size=min(k_edges, len(pairs)), replace=False)
        rand_edges = [pairs[i] for i in chosen_idx]
        rand_scores.append(score_narrative_edges(rand_edges, G_M, train_supported_pairs=train_supported))

    # 2b. Graph-Inverted narratives (all edges reversed)
    inv_graph_scores = [
        score_narrative_edges([(v, u) for (u, v) in r["extraction"]["edges"]], G_M, train_supported_pairs=train_supported)
        for r in real_records
    ]

    # 2c. Result-Directed subset (edges touching Tier 3 Result.*: Real vs Reversed)
    res_real_scores, res_inv_scores = [], []
    for r in real_records:
        res_edges = [
            (u, v)
            for (u, v) in r["extraction"]["edges"]
            if get_macro_group(u) != get_macro_group(v) and (get_tier(u) == 3 or get_tier(v) == 3)
        ]
        if res_edges:
            res_real_scores.append(score_narrative_edges(res_edges, G_M, train_supported_pairs=train_supported))
            res_inv_scores.append(score_narrative_edges([(v, u) for (u, v) in res_edges], G_M, train_supported_pairs=train_supported))

    # 2d. Controlled End-to-End Text-Inverted narratives (N=12): explicit Result -> Anomaly/Problem
    ctrl_inv_cache = os.path.join(OUT_DIR, "controlled_text_inverted_12.json")
    if os.path.exists(ctrl_inv_cache):
        with open(ctrl_inv_cache, "r", encoding="utf-8") as f:
            ctrl_inv_records = json.load(f)
        for rec in ctrl_inv_records:
            rec["scoring"] = score_narrative_edges(rec["extraction"]["edges"], G_M, train_supported_pairs=train_supported)
        print(f"Loaded {len(ctrl_inv_records)} cached controlled text-inverted narratives.")
    else:
        ctrl_inv_records = []
        print(f"  Generating & extracting {N_CTRL_TEXT_INV} controlled Result->Cause text-inverted narratives...")
        cand_indices = [
            i
            for i in range(N_REAL)
            if real_records[i]["scoring"]["has_valid_edges"]
            and df_op.iloc[i][anom_cols].sum() > 0
            and df_op.iloc[i][res_cols].sum() > 0
        ][:N_CTRL_TEXT_INV]
        for k_i, idx in enumerate(cand_indices):
            row = df_op.iloc[idx]
            act_res = [c for c in res_cols if row[c] == 1]
            act_anom = [c for c in anom_cols if row[c] == 1]
            act_prob = [c for c in prob_cols if row[c] == 1]
            inv_narr = generate_controlled_inverted_narrative(act_res, act_anom, act_prob, model=DEFAULT_MODEL, seed=200 + idx)
            ext_inv = run_step1_and_step2(inv_narr, retriever, model=DEFAULT_MODEL, temperature=0.0, seed=42)
            sc_inv = score_narrative_edges(ext_inv["edges"], G_M, train_supported_pairs=train_supported)
            ctrl_inv_records.append(
                {
                    "eval_idx": int(idx),
                    "active_results": act_res,
                    "active_anomalies": act_anom,
                    "inverted_narrative": inv_narr,
                    "extraction": ext_inv,
                    "scoring": sc_inv,
                }
            )
            print(
                f"    [CtrlTextInv {k_i+1:2d}/{len(cand_indices)}, idx={idx:2d}] edges={sc_inv['n_edges']} | "
                f"orig_mb={real_records[idx]['scoring']['s_nar_mech_backed']} vs inv_mb={sc_inv['s_nar_mech_backed']}"
            )
        with open(ctrl_inv_cache, "w", encoding="utf-8") as f:
            json.dump(ctrl_inv_records, f, indent=2)

    ctrl_indices = [rec["eval_idx"] for rec in ctrl_inv_records]
    study2_results = {}
    for metric_key in ["s_nar_edge_legacy", "s_nar_path2", "s_nar_mech_backed"]:
        real_vals = [r["scoring"][metric_key] for r in real_records]
        rand_vals = [s[metric_key] for s in rand_scores]
        inv_g_vals = [s[metric_key] for s in inv_graph_scores]
        res_r_vals = [s[metric_key] for s in res_real_scores]
        res_i_vals = [s[metric_key] for s in res_inv_scores]
        ctrl_real_vals = [real_records[idx]["scoring"][metric_key] for idx in ctrl_indices]
        ctrl_inv_vals = [rec["scoring"][metric_key] for rec in ctrl_inv_records]

        study2_results[metric_key] = {
            "real_vs_random": sep_metrics(real_vals, rand_vals),
            "real_vs_graph_inverted_all": sep_metrics(real_vals, inv_g_vals),
            "real_vs_graph_inverted_result_edges": sep_metrics(res_r_vals, res_i_vals),
            "real_vs_controlled_text_inverted": sep_metrics(ctrl_real_vals, ctrl_inv_vals),
        }
        m = study2_results[metric_key]
        print(
            f"  {metric_key:<18} | Real({m['real_vs_random']['pos_mean']}) vs Rand({m['real_vs_random']['neg_mean']}) "
            f"AUROC={m['real_vs_random']['auroc']} (p={m['real_vs_random']['p_value']:.4g}) | "
            f"ResEdges Real({m['real_vs_graph_inverted_result_edges']['pos_mean']}) vs Inv({m['real_vs_graph_inverted_result_edges']['neg_mean']}) "
            f"AUROC={m['real_vs_graph_inverted_result_edges']['auroc']} (p={m['real_vs_graph_inverted_result_edges']['p_value']:.4g}) | "
            f"CtrlTextInv({m['real_vs_controlled_text_inverted']['neg_mean']}) AUROC={m['real_vs_controlled_text_inverted']['auroc']}"
        )

    # ------------------------------------------------------------------
    # 3. Study 3: True LLM Extractor Stability / Variance Study (R2.3)
    # ------------------------------------------------------------------
    print(f"\n=== STUDY 3: LLM Extractor Stability ({N_STABILITY} reports x 3 runs, distinct seeds 100-102, T=0.0 vs T=0.3) ===")
    stab_cache = os.path.join(OUT_DIR, "stability_study_v2.json")
    if os.path.exists(stab_cache):
        with open(stab_cache, "r", encoding="utf-8") as f:
            stab_summary = json.load(f)
        print("Loaded cached Study 3 v2 stability results.")
    else:
        stab_summary = {}
        for temp in [0.0, 0.3]:
            stds_p2, stds_mb, node_jaccards, edge_jaccards = [], [], [], []
            per_report_log = []
            for idx in range(N_STABILITY):
                narr = str(df_op.iloc[idx]["Narrative"])
                run_p2, run_mb, run_nodes, run_edges = [], [], [], []
                for rep in range(3):
                    ex = run_step1_and_step2(narr, retriever, model=DEFAULT_MODEL, temperature=temp, seed=100 + rep)
                    sc = score_narrative_edges(ex["edges"], G_M, train_supported_pairs=train_supported)
                    if sc["s_nar_path2"] is not None:
                        run_p2.append(sc["s_nar_path2"])
                    if sc["s_nar_mech_backed"] is not None:
                        run_mb.append(sc["s_nar_mech_backed"])
                    run_nodes.append(set(ex["nodes"]))
                    run_edges.append(set(ex["edges"]))
                if len(run_p2) >= 2:
                    stds_p2.append(float(np.std(run_p2)))
                if len(run_mb) >= 2:
                    stds_mb.append(float(np.std(run_mb)))
                rep_nj, rep_ej = [], []
                for a in range(3):
                    for b in range(a + 1, 3):
                        un_n = len(run_nodes[a] | run_nodes[b])
                        if un_n > 0:
                            nj = len(run_nodes[a] & run_nodes[b]) / un_n
                            node_jaccards.append(nj)
                            rep_nj.append(nj)
                        un_e = len(run_edges[a] | run_edges[b])
                        if un_e > 0:
                            ej = len(run_edges[a] & run_edges[b]) / un_e
                            edge_jaccards.append(ej)
                            rep_ej.append(ej)
                per_report_log.append(
                    {
                        "eval_idx": idx,
                        "s_nar_path2_runs": run_p2,
                        "s_nar_mech_backed_runs": run_mb,
                        "mean_node_jaccard": round(float(np.mean(rep_nj)), 4) if rep_nj else 0.0,
                        "mean_edge_jaccard": round(float(np.mean(rep_ej)), 4) if rep_ej else 0.0,
                    }
                )
            stab_summary[f"T={temp}"] = {
                "n_reports": N_STABILITY,
                "n_reps": 3,
                "seeds": [100, 101, 102],
                "mean_std_s_nar_path2": round(float(np.mean(stds_p2)), 4) if stds_p2 else 0.0,
                "median_std_s_nar_path2": round(float(np.median(stds_p2)), 4) if stds_p2 else 0.0,
                "mean_std_s_nar_mech_backed": round(float(np.mean(stds_mb)), 4) if stds_mb else 0.0,
                "median_std_s_nar_mech_backed": round(float(np.median(stds_mb)), 4) if stds_mb else 0.0,
                "mean_pairwise_node_jaccard": round(float(np.mean(node_jaccards)), 4) if node_jaccards else 0.0,
                "mean_pairwise_edge_jaccard": round(float(np.mean(edge_jaccards)), 4) if edge_jaccards else 0.0,
                "per_report": per_report_log,
            }
            print(
                f"  T={temp}: std(path2)={stab_summary[f'T={temp}']['mean_std_s_nar_path2']:.4f}, "
                f"std(mech)={stab_summary[f'T={temp}']['mean_std_s_nar_mech_backed']:.4f}, "
                f"NodeJ={stab_summary[f'T={temp}']['mean_pairwise_node_jaccard']:.4f}, "
                f"EdgeJ={stab_summary[f'T={temp}']['mean_pairwise_edge_jaccard']:.4f}"
            )
        with open(stab_cache, "w", encoding="utf-8") as f:
            json.dump(stab_summary, f, indent=2)

    # ------------------------------------------------------------------
    # 4. Study 4: End-to-End Step 4 CCS Combination (fixes legacy CCS.py:203 bug)
    # ------------------------------------------------------------------
    print("\n=== STUDY 4: End-to-End Step 4 CCS Combination (fixes CCS.py:203 bug) ===")
    df_tr_mod, _, _ = load_asrs_splits(
        train_path="../../data/datasets/ASRS_train.csv",
        test_path="../../data/datasets/ASRS_test.csv",
        include_primary_problem=False,
    )
    X_tr = df_tr_mod[nodes].to_numpy(dtype=np.float64)
    x_nom, _ = build_nominal_event_vector(nodes, df_tr_mod)
    ensemble = BootstrapSCMEnsemble(G_M, nodes, n_bootstrap=25, seed=SEED).fit(X_tr)

    X_real = df_op[nodes].to_numpy(dtype=np.float64)
    macro_to_idx: Dict[str, List[int]] = {}
    for i, c in enumerate(nodes):
        macro_to_idx.setdefault(get_macro_group(c), []).append(i)
    X_rand = np.zeros_like(X_real)
    for i in range(N_REAL):
        for m, idxs in macro_to_idx.items():
            k = int(X_real[rng.integers(0, N_REAL), idxs].sum())
            if m == "Result" and k == 0:
                k = 1
            if k > 0:
                X_rand[i, rng.choice(idxs, size=min(k, len(idxs)), replace=False)] = 1.0

    res_idx = [nodes.index(c) for c in res_cols]
    X_rswap = X_real.copy()
    for i in range(N_REAL):
        act_r = [j for j in res_idx if X_real[i, j] == 1]
        inact_r = [j for j in res_idx if X_real[i, j] == 0]
        X_rswap[i, res_idx] = 0.0
        X_rswap[i, rng.choice(inact_r, size=min(len(act_r), len(inact_r)), replace=False)] = 1.0

    s_str_real, _ = ensemble.score_events(X_real, baseline="nominal", scope="tiered_chain_geom", x_nominal=x_nom)
    s_str_rand, _ = ensemble.score_events(X_rand, baseline="nominal", scope="tiered_chain_geom", x_nominal=x_nom)
    s_str_rswap, _ = ensemble.score_events(X_rswap, baseline="nominal", scope="tiered_chain_geom", x_nominal=x_nom)

    # Combine with primary S_nar = s_nar_mech_backed (and also compute pure-DAG s_nar_path2)
    def _combine_all(metric_key: str) -> Dict[str, Any]:
        ccs_real, ccs_rand, ccs_rswap = [], [], []
        ccs_ctrl_real, ccs_ctrl_inv = [], []
        n_fb = 0
        for i in range(N_REAL):
            n_ev = int(X_real[i].sum())
            n_e = len(real_records[i]["extraction"]["nodes"])
            c_r = combine_ccs(s_str_real[i], real_records[i]["scoring"][metric_key], n_e, n_ev)
            if c_r["used_fallback_str_only"]:
                n_fb += 1
            ccs_real.append(c_r["ccs"])
            ccs_rand.append(combine_ccs(s_str_rand[i], rand_scores[i][metric_key], n_e, int(X_rand[i].sum()))["ccs"])
            ccs_rswap.append(combine_ccs(s_str_rswap[i], real_records[i]["scoring"][metric_key], n_e, int(X_rswap[i].sum()))["ccs"])

        for rec in ctrl_inv_records:
            idx = rec["eval_idx"]
            n_ev = int(X_real[idx].sum())
            n_e_r = len(real_records[idx]["extraction"]["nodes"])
            n_e_i = len(rec["extraction"]["nodes"])
            ccs_ctrl_real.append(combine_ccs(s_str_real[idx], real_records[idx]["scoring"][metric_key], n_e_r, n_ev)["ccs"])
            ccs_ctrl_inv.append(combine_ccs(s_str_real[idx], rec["scoring"][metric_key], n_e_i, n_ev)["ccs"])

        return {
            "fallback_to_s_str_count_real": n_fb,
            "ccs_real_list": ccs_real,
            "ccs_rand_list": ccs_rand,
            "ccs_rswap_list": ccs_rswap,
            "ccs_ctrl_real_list": ccs_ctrl_real,
            "ccs_ctrl_inv_list": ccs_ctrl_inv,
            "real_vs_random": sep_metrics(ccs_real, ccs_rand),
            "real_vs_result_swap": sep_metrics(ccs_real, ccs_rswap),
            "real_vs_ctrl_inverted_story": sep_metrics(ccs_ctrl_real, ccs_ctrl_inv),
            "paired_ctrl_drop_mean": round(float(np.mean(np.array(ccs_ctrl_real) - np.array(ccs_ctrl_inv))), 4),
            "paired_ctrl_pct_dropped": round(
                100.0 * float(np.mean(np.array(ccs_ctrl_inv) < np.array(ccs_ctrl_real))), 1
            ),
        }

    comb_mb = _combine_all("s_nar_mech_backed")
    comb_p2 = _combine_all("s_nar_path2")

    study4_summary = {
        "n_eval": N_REAL,
        "n_ctrl_text_inv": len(ctrl_inv_records),
        "S_str_only": {
            "real_vs_random": sep_metrics(s_str_real.tolist(), s_str_rand.tolist()),
            "real_vs_result_swap": sep_metrics(s_str_real.tolist(), s_str_rswap.tolist()),
            "real_vs_ctrl_inverted_story": sep_metrics(
                [float(s_str_real[i]) for i in ctrl_indices],
                [float(s_str_real[i]) for i in ctrl_indices],
            ),
        },
        "CCS_v2_mech_backed": {k: v for k, v in comb_mb.items() if not k.endswith("_list")},
        "CCS_v2_path2_pure_dag": {k: v for k, v in comb_p2.items() if not k.endswith("_list")},
    }
    print(
        "  S_str only       -> Rand:", study4_summary["S_str_only"]["real_vs_random"]["auroc"],
        "| ResSwap:", study4_summary["S_str_only"]["real_vs_result_swap"]["auroc"],
        "| CtrlInvStory:", study4_summary["S_str_only"]["real_vs_ctrl_inverted_story"]["auroc"],
    )
    print(
        "  CCS v2 (path2)   -> Rand:", study4_summary["CCS_v2_path2_pure_dag"]["real_vs_random"]["auroc"],
        "| ResSwap:", study4_summary["CCS_v2_path2_pure_dag"]["real_vs_result_swap"]["auroc"],
        "| CtrlInvStory:", study4_summary["CCS_v2_path2_pure_dag"]["real_vs_ctrl_inverted_story"]["auroc"],
        f"(paired drop={study4_summary['CCS_v2_path2_pure_dag']['paired_ctrl_drop_mean']:+.4f}, {study4_summary['CCS_v2_path2_pure_dag']['paired_ctrl_pct_dropped']}% dropped)",
    )
    print(
        "  CCS v2 (mech)    -> Rand:", study4_summary["CCS_v2_mech_backed"]["real_vs_random"]["auroc"],
        "| ResSwap:", study4_summary["CCS_v2_mech_backed"]["real_vs_result_swap"]["auroc"],
        "| CtrlInvStory:", study4_summary["CCS_v2_mech_backed"]["real_vs_ctrl_inverted_story"]["auroc"],
        f"(paired drop={study4_summary['CCS_v2_mech_backed']['paired_ctrl_drop_mean']:+.4f}, {study4_summary['CCS_v2_mech_backed']['paired_ctrl_pct_dropped']}% dropped)",
    )

    # ------------------------------------------------------------------
    # 5. Save full report + qualitative examples + publication-ready plot
    # ------------------------------------------------------------------
    full_report = {
        "study1_extraction_quality": study1_summary,
        "tier_boundary_directional_diagnostic": tier_diag,
        "study2_scoring_comparison": study2_results,
        "study3_llm_stability": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_report"} for k, v in stab_summary.items()
        },
        "study4_end_to_end_ccs": study4_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "point4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    sorted_by_nar = sorted(with_scorable_edges, key=lambda r: -(r["scoring"]["s_nar_mech_backed"] or 0.0))
    # Pick best illustrative controlled text-inverted pair (largest positive drop)
    best_pair = None
    best_drop = -999.0
    for rec in ctrl_inv_records:
        idx = rec["eval_idx"]
        o_sc = real_records[idx]["scoring"]["s_nar_mech_backed"]
        i_sc = rec["scoring"]["s_nar_mech_backed"]
        if o_sc is not None and i_sc is not None and (o_sc - i_sc) > best_drop:
            best_drop = o_sc - i_sc
            best_pair = {"original": real_records[idx], "controlled_text_inverted": rec}

    qual_examples = {
        "high_consistency_example": sorted_by_nar[0] if sorted_by_nar else None,
        "low_consistency_example": sorted_by_nar[-1] if sorted_by_nar else None,
        "controlled_text_inverted_pair": best_pair,
    }
    with open(os.path.join(OUT_DIR, "qualitative_examples.json"), "w", encoding="utf-8") as f:
        json.dump(qual_examples, f, indent=2)

    # 2-panel publication-ready boxplot figure (matplotlib 3.11 tick_labels=)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    r_mb = [r["scoring"]["s_nar_mech_backed"] for r in real_records if r["scoring"]["s_nar_mech_backed"] is not None]
    rn_mb = [s["s_nar_mech_backed"] for s in rand_scores if s["s_nar_mech_backed"] is not None]
    rr_mb = [s["s_nar_mech_backed"] for s in res_real_scores if s["s_nar_mech_backed"] is not None]
    ri_mb = [s["s_nar_mech_backed"] for s in res_inv_scores if s["s_nar_mech_backed"] is not None]
    ci_mb = [rec["scoring"]["s_nar_mech_backed"] for rec in ctrl_inv_records if rec["scoring"]["s_nar_mech_backed"] is not None]

    bp0 = axes[0].boxplot(
        [r_mb, rn_mb, rr_mb, ri_mb, ci_mb],
        tick_labels=[
            f"Real\n(N={len(r_mb)})",
            f"Random\n(N={len(rn_mb)})",
            f"Real\nRes-Edges",
            f"Inverted\nRes-Edges",
            f"Ctrl Text-Inv\n(N={len(ci_mb)})",
        ],
        patch_artist=True,
    )
    colors0 = ["#2b8cbe", "#d95f0e", "#31a354", "#de2d26", "#756bb1"]
    for patch, col in zip(bp0["boxes"], colors0):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[0].set_ylabel("Narrative Plausibility Score ($S_{nar}$, Mech-Backed)")
    axes[0].set_title("Step 3: Narrative Component Discrimination")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(axis="y", alpha=0.3)

    bp1 = axes[1].boxplot(
        [
            comb_mb["ccs_real_list"],
            comb_mb["ccs_rand_list"],
            comb_mb["ccs_rswap_list"],
            comb_mb["ccs_ctrl_inv_list"],
        ],
        tick_labels=[
            f"Real\n(N={N_REAL})",
            f"Random\n(N={N_REAL})",
            f"Result-Swap\n(N={N_REAL})",
            f"Ctrl Inv-Story\n(N={len(ctrl_inv_records)})",
        ],
        patch_artist=True,
    )
    colors1 = ["#2b8cbe", "#d95f0e", "#e6ab02", "#756bb1"]
    for patch, col in zip(bp1["boxes"], colors1):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[1].set_ylabel("Combined CCS v2 ($S_{str} + S_{nar}$)")
    axes[1].set_title("Step 4: End-to-End Combined CCS v2")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "point4_narrative_validation.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "point4_narrative_validation.png"), dpi=160)
    plt.close()

    print(f"\nPoint 4 validation suite finished in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
