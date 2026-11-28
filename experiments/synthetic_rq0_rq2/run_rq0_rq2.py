"""
Point 5 — Synthetic Validation Suite: RQ0 (Sanity / Construction Check) & RQ2 (Probabilistic + Structural Stress Tests).

Addresses Reviewer 3.2 comprehensively:
  - RQ0 (Ideal Anchor / Construction Check):
      Evaluates S_str (nominal, marginal_norm, all_zero × direct_all_ancestors vs tiered_chain_geom),
      S_nar (legacy L=1 vs path2 L<=2), and combined CCS v2 under ideal conditions (eta=0, exact DAG & SCM)
      across Valid, Invalid_Random, Invalid_ResultSwap, Invalid_AnomalySwap, and Invalid_NarrativeInverted.
  - RQ2a (Genuine Probabilistic Noise — NO 0.5 threshold artifact! + Finite-Sample Estimation):
      Sweeps symmetric mechanism bit-flip noise eta in {0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30}
      comparing Oracle SCM vs FastBinarySCM fitted on finite observational data N in {500, 2000, 5000}.
  - RQ2b (Controlled Structural Misspecification of the DAG, anchored at 0% = Ideal DAG):
      Sweeps Edge Deletion, Edge Addition, Edge Reversal, and Unobserved Confounders,
      reporting S_str, S_nar, and combined CCS separately.
  - RQ2c (End-to-End Causal Discovery on Synthetic Data):
      Runs DAGMA-Linear+Bias (Point 2 winner) vs legacy DAGMA-Linear (no bias) directly on N=3000
      observational samples from the synthetic ground-truth SCM, evaluating structural recovery
      (Edge F1, SHD) and downstream CCS performance vs the Oracle DAG.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../ccs_formulation")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../narrative_v2")))

from algorithms import run_dagma_linear, run_dagma_linear_biased
from ccs_variants import FastBinarySCM
from pipeline import combine_ccs
from synthetic_domain import (
    OracleNoisyORSCM,
    SyntheticGroundTruth,
    corrupt_dag_add,
    corrupt_dag_confounders,
    corrupt_dag_delete,
    corrupt_dag_reverse,
    generate_evaluation_cohorts,
    generate_synthetic_ground_truth,
    sample_observational_data,
    synthetic_macro_group,
    synthetic_tier,
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

N_REPS = 5
N_EVAL_PER_COHORT = 120


# ---------------------------------------------------------------------------
# Unified S_str & S_nar scorers for the 4-tier synthetic domain
# ---------------------------------------------------------------------------
def score_s_str_synthetic(
    scm,
    X_events: np.ndarray,
    nodes: List[str],
    x_nominal: np.ndarray,
    baseline: str = "nominal",
    scope: str = "tiered_chain_geom",
) -> np.ndarray:
    """
    Compute S_str on the 4-tier synthetic domain (exact mirror of Point 3's ccs_variants.py).
    Supports OracleNoisyORSCM and FastBinarySCM identically.
    """
    N, d = X_events.shape
    tiers = np.array([synthetic_tier(n) for n in nodes], dtype=int)
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    res_nodes = [n for n in nodes if synthetic_tier(n) == 3]
    anom_nodes = [n for n in nodes if synthetic_tier(n) == 2]

    x_zero = np.zeros((1, d), dtype=np.float64)
    x_nom = x_nominal.reshape(1, d)

    def _node_delta(target: str) -> np.ndarray:
        p_alt = scm.predict_node_prob_direct(target, X_events)
        if baseline == "all_zero":
            p_ref = float(scm.predict_node_prob_direct(target, x_zero)[0])
            raw = np.maximum(0.0, p_alt - p_ref)
        elif baseline == "nominal":
            p_ref = float(scm.predict_node_prob_direct(target, x_nom)[0])
            raw = np.maximum(0.0, p_alt - p_ref)
        elif baseline == "marginal_norm":
            p_ref = float(scm.base_rates[target])
            raw = np.maximum(0.0, p_alt - p_ref) / max(1e-6, 1.0 - p_ref)
        else:
            raise ValueError(f"Unknown baseline: {baseline}")
        return np.clip(raw, 0.0, 1.0)

    res_deltas = {r: _node_delta(r) for r in res_nodes}
    anom_deltas = {a: _node_delta(a) for a in anom_nodes}

    scores = np.zeros(N, dtype=np.float64)
    for i in range(N):
        act_r = [r for r in res_nodes if X_events[i, node_to_idx[r]] == 1.0]
        s_res = float(np.mean([res_deltas[r][i] for r in act_r])) if act_r else 0.0
        if scope == "direct_all_ancestors":
            scores[i] = s_res
        elif scope == "tiered_chain_geom":
            act_a = [a for a in anom_nodes if X_events[i, node_to_idx[a]] == 1.0]
            if act_a:
                s_anom = float(np.mean([anom_deltas[a][i] for a in act_a]))
                scores[i] = float(np.sqrt(max(0.0, s_res * s_anom)))
            else:
                scores[i] = s_res
        else:
            raise ValueError(f"Unknown scope: {scope}")
    return scores


def score_s_nar_synthetic(
    edges: List[Tuple[str, str]],
    G_M: nx.DiGraph,
    variant: str = "path2",
    path2_decay: float = 0.70,
) -> Optional[float]:
    """Score narrative edges on the synthetic domain using exact Point 4 rules (`legacy` L=1 vs `path2` L<=2)."""
    scorable = [
        (u, v)
        for (u, v) in edges
        if u in G_M and v in G_M and synthetic_macro_group(u) != synthetic_macro_group(v)
    ]
    if not scorable:
        return None

    nc = 0.0
    ni = 0
    na = 0
    for u, v in scorable:
        if variant == "legacy":
            if G_M.has_edge(u, v):
                nc += 1.0
            elif G_M.has_edge(v, u):
                ni += 1
            else:
                na += 1
        elif variant == "path2":
            sp = nx.shortest_path_length(G_M, u, v) if nx.has_path(G_M, u, v) else 99
            rsp = nx.shortest_path_length(G_M, v, u) if nx.has_path(G_M, v, u) else 99
            is_res_out = (synthetic_tier(u) == 3) and (synthetic_tier(v) < 3)
            if sp == 1:
                nc += 1.0
            elif sp == 2:
                nc += path2_decay
            elif rsp <= 2 or is_res_out:
                ni += 1
            else:
                na += 1
        else:
            raise ValueError(f"Unknown variant: {variant}")

    denom = 2 * ni + na + nc
    return float(1.0 - (2 * ni + na) / denom) if denom > 0 else None


def score_cohort_full(
    scm,
    G_M: nx.DiGraph,
    cohort_data: Dict[str, object],
    nodes: List[str],
    x_nominal: np.ndarray,
    baseline: str = "nominal",
    scope: str = "tiered_chain_geom",
    nar_variant: str = "path2",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (s_str_arr, s_nar_arr, ccs_arr) for a single cohort."""
    X = cohort_data["X"]
    nar_list = cohort_data["nar_edges"]
    s_str = score_s_str_synthetic(scm, X, nodes, x_nominal, baseline=baseline, scope=scope)
    s_nar = np.zeros(len(X), dtype=np.float64)
    ccs = np.zeros(len(X), dtype=np.float64)
    for i in range(len(X)):
        sn = score_s_nar_synthetic(nar_list[i], G_M, variant=nar_variant)
        s_nar[i] = np.nan if sn is None else sn
        n_e = len({u for e in nar_list[i] for u in e})
        n_ev = int(X[i].sum())
        ccs[i] = combine_ccs(float(s_str[i]), sn, n_e, n_ev)["ccs"]
    return s_str, s_nar, ccs


def safe_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    p = pos[~np.isnan(pos)]
    n = neg[~np.isnan(neg)]
    if len(p) < 2 or len(n) < 2:
        return float("nan")
    y = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
    s = np.concatenate([p, n])
    return float(roc_auc_score(y, s))


def graph_recovery_metrics(G_true: nx.DiGraph, G_hat: nx.DiGraph) -> Dict[str, float]:
    e_true = set(G_true.edges())
    e_hat = set(G_hat.edges())
    tp = len(e_true & e_hat)
    fp = len(e_hat - e_true)
    fn = len(e_true - e_hat)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    # SHD: extra + missing + reversed (counting reversals once)
    rev = sum(1 for (u, v) in (e_hat - e_true) if (v, u) in (e_true - e_hat))
    shd = (fp - rev) + (fn - rev) + rev
    return {
        "n_true_edges": len(e_true),
        "n_hat_edges": len(e_hat),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "edge_f1": round(f1, 4),
        "shd": int(shd),
    }


def _dagma_synthetic_tiered(X: np.ndarray, nodes: List[str], biased: bool = True, w_threshold: float = 0.35) -> nx.DiGraph:
    """Run DAGMA-Linear+Bias or legacy DAGMA-Linear (no bias) with exact synthetic tier exclusions."""
    d = len(nodes)
    # Build synthetic tier exclusion list (forbid Tier(u) >= Tier(v) or same macro group)
    exclude = []
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i == j:
                continue
            if synthetic_tier(u) >= synthetic_tier(v) or synthetic_macro_group(u) == synthetic_macro_group(v):
                exclude.append((i, j))

    # Temporarily compute via torch directly using the same biased/unbiased objective from algorithms.py
    import torch
    import torch.nn.functional as F

    mask = np.ones((d, d), dtype=np.float64)
    np.fill_diagonal(mask, 0.0)
    for u_i, v_i in exclude:
        mask[u_i, v_i] = 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    n = X.shape[0]
    X_t = torch.tensor(X, dtype=dtype, device=device)
    Id = torch.eye(d, dtype=dtype, device=device)
    mask_t = torch.tensor(mask, dtype=dtype, device=device)

    W = torch.zeros((d, d), dtype=dtype, device=device)
    p_emp = np.clip(X.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b = torch.tensor(np.log(p_emp / (1.0 - p_emp)), dtype=dtype, device=device) if biased else torch.zeros(d, dtype=dtype, device=device)
    lambda1 = 0.008 if biased else 0.02

    mu = 1.0
    s_list = [1.0, 0.9, 0.8, 0.7]
    with torch.no_grad():
        for t, s_v in enumerate(s_list):
            lr_cur = 0.003
            om_W = torch.zeros_like(W)
            ov_W = torch.zeros_like(W)
            om_b = torch.zeros_like(b)
            ov_b = torch.zeros_like(b)
            obj_prev = 1e16
            iters = 6000 if t == len(s_list) - 1 else 3000
            for it in range(1, iters + 1):
                M = torch.linalg.inv(s_v * Id - W * W) + 1e-16
                if bool(torch.any(M < 0).item()):
                    lr_cur *= 0.5
                    if lr_cur < 1e-6:
                        break
                    continue
                R = X_t @ W + (b.unsqueeze(0) if biased else 0.0)
                diff = (torch.sigmoid(R) - X_t) / float(n)
                G_W = mu * (X_t.T @ diff + lambda1 * torch.sign(W)) + 2.0 * W * M.T
                om_W.mul_(0.99).add_(G_W, alpha=0.01)
                ov_W.mul_(0.999).addcmul_(G_W, G_W, value=0.001)
                W.sub_((om_W / (1.0 - 0.99**it)) / (torch.sqrt(ov_W / (1.0 - 0.999**it)) + 1e-8), alpha=lr_cur)
                if biased:
                    G_b = mu * diff.sum(dim=0)
                    om_b.mul_(0.99).add_(G_b, alpha=0.01)
                    ov_b.mul_(0.999).addcmul_(G_b, G_b, value=0.001)
                    b.sub_((om_b / (1.0 - 0.99**it)) / (torch.sqrt(ov_b / (1.0 - 0.999**it)) + 1e-8), alpha=lr_cur * 5.0)
                W.mul_(mask_t)
                if it % 250 == 0 or it == iters:
                    R2 = X_t @ W + (b.unsqueeze(0) if biased else 0.0)
                    sc = float((F.softplus(R2) - X_t * R2).sum().item() / n)
                    _, ld = torch.linalg.slogdet(s_v * Id - W * W)
                    obj_new = mu * (sc + lambda1 * float(W.abs().sum().item())) + float(-ld.item() + d * np.log(s_v))
                    if np.isfinite(obj_new) and abs((obj_prev - obj_new) / max(abs(obj_prev), 1e-12)) <= 1e-5:
                        break
                    obj_prev = obj_new
            mu *= 0.1

    W_np = W.detach().cpu().numpy().astype(np.float64)
    G_hat = nx.DiGraph()
    G_hat.add_nodes_from(nodes)
    # Add edges above threshold in descending weight order (guaranteed acyclic due to strict tier order)
    for i in range(d):
        for j in range(d):
            if mask[i, j] > 0.5 and abs(W_np[i, j]) >= w_threshold:
                G_hat.add_edge(nodes[i], nodes[j], weight=float(W_np[i, j]))
    return G_hat


def main():
    t0 = time.time()
    gts = [generate_synthetic_ground_truth(seed=100 + r) for r in range(N_REPS)]
    cohorts_all = [generate_evaluation_cohorts(gts[r], n_per_cohort=N_EVAL_PER_COHORT, seed=200 + r) for r in range(N_REPS)]

    # ==================================================================
    # RQ0: Ideal Sanity / Construction Check (eta = 0.0, Oracle DAG & SCM)
    # ==================================================================
    print("=== RQ0: Ideal Sanity / Construction Check (eta=0, Oracle DAG & SCM, 5 reps x 120 events) ===")
    rq0_rows = []
    for scope in ["direct_all_ancestors", "tiered_chain_geom"]:
        for baseline in ["nominal", "marginal_norm", "all_zero"]:
            for nar_var in ["legacy", "path2"]:
                if scope == "direct_all_ancestors" and nar_var == "legacy":
                    pass
                elif scope == "tiered_chain_geom" and baseline != "nominal" and nar_var == "legacy":
                    continue
                elif scope == "direct_all_ancestors" and baseline != "nominal":
                    continue

                agg = {c: {"s_str": [], "s_nar": [], "ccs": []} for c in cohorts_all[0].keys()}
                for r in range(N_REPS):
                    gt = gts[r]
                    oracle = OracleNoisyORSCM(gt, eta=0.0, use_noisy_or=True)
                    for cname, cdata in cohorts_all[r].items():
                        ss, sn, cc = score_cohort_full(
                            oracle, gt.G, cdata, gt.nodes, gt.x_nominal, baseline=baseline, scope=scope, nar_variant=nar_var
                        )
                        agg[cname]["s_str"].append(ss)
                        agg[cname]["s_nar"].append(sn)
                        agg[cname]["ccs"].append(cc)

                pooled = {c: {k: np.concatenate(v) for k, v in d.items()} for c, d in agg.items()}
                row = {
                    "scope": scope,
                    "baseline": baseline,
                    "nar_variant": nar_var,
                    "valid_s_str_mean": round(float(np.mean(pooled["Valid"]["s_str"])), 4),
                    "valid_s_nar_mean": round(float(np.nanmean(pooled["Valid"]["s_nar"])), 4),
                    "valid_ccs_mean": round(float(np.mean(pooled["Valid"]["ccs"])), 4),
                    "rand_ccs_mean": round(float(np.mean(pooled["Invalid_Random"]["ccs"])), 4),
                    "rswap_s_str_mean": round(float(np.mean(pooled["Invalid_ResultSwap"]["s_str"])), 4),
                    "aswap_s_str_mean": round(float(np.mean(pooled["Invalid_AnomalySwap"]["s_str"])), 4),
                    "narinv_s_nar_mean": round(float(np.nanmean(pooled["Invalid_NarrativeInverted"]["s_nar"])), 4),
                    "auroc_s_str_vs_rand": round(safe_auroc(pooled["Valid"]["s_str"], pooled["Invalid_Random"]["s_str"]), 4),
                    "auroc_s_str_vs_rswap": round(safe_auroc(pooled["Valid"]["s_str"], pooled["Invalid_ResultSwap"]["s_str"]), 4),
                    "auroc_s_str_vs_aswap": round(safe_auroc(pooled["Valid"]["s_str"], pooled["Invalid_AnomalySwap"]["s_str"]), 4),
                    "auroc_s_str_vs_narinv": round(safe_auroc(pooled["Valid"]["s_str"], pooled["Invalid_NarrativeInverted"]["s_str"]), 4),
                    "auroc_s_nar_vs_rand": round(safe_auroc(pooled["Valid"]["s_nar"], pooled["Invalid_Random"]["s_nar"]), 4),
                    "auroc_s_nar_vs_narinv": round(safe_auroc(pooled["Valid"]["s_nar"], pooled["Invalid_NarrativeInverted"]["s_nar"]), 4),
                    "auroc_ccs_vs_rand": round(safe_auroc(pooled["Valid"]["ccs"], pooled["Invalid_Random"]["ccs"]), 4),
                    "auroc_ccs_vs_rswap": round(safe_auroc(pooled["Valid"]["ccs"], pooled["Invalid_ResultSwap"]["ccs"]), 4),
                    "auroc_ccs_vs_aswap": round(safe_auroc(pooled["Valid"]["ccs"], pooled["Invalid_AnomalySwap"]["ccs"]), 4),
                    "auroc_ccs_vs_narinv": round(safe_auroc(pooled["Valid"]["ccs"], pooled["Invalid_NarrativeInverted"]["ccs"]), 4),
                }
                rq0_rows.append(row)
                print(
                    f"  {scope:<20} | {baseline:<13} | {nar_var:<6} || "
                    f"S_str(Valid/RSwap/ASwap)={row['valid_s_str_mean']:.3f}/{row['rswap_s_str_mean']:.3f}/{row['aswap_s_str_mean']:.3f} "
                    f"AUROC(ASwap)={row['auroc_s_str_vs_aswap']:.4f} | "
                    f"S_nar(Valid/Inv)={row['valid_s_nar_mean']:.3f}/{row['narinv_s_nar_mean']:.3f} "
                    f"AUROC(NarInv)={row['auroc_s_nar_vs_narinv']:.4f} | "
                    f"CCS AUROC(Rand/RSwap/ASwap/NarInv)={row['auroc_ccs_vs_rand']:.3f}/{row['auroc_ccs_vs_rswap']:.3f}/{row['auroc_ccs_vs_aswap']:.3f}/{row['auroc_ccs_vs_narinv']:.3f}"
                )

    df_rq0 = pd.DataFrame(rq0_rows)
    df_rq0.to_csv(os.path.join(OUT_DIR, "rq0_sanity_check.csv"), index=False)

    # ==================================================================
    # RQ2a: Genuine Probabilistic Noise (NO 0.5 threshold!) & Finite Sample Size
    # ==================================================================
    print("\n=== RQ2a: Genuine Probabilistic Mechanism Noise (eta=0.00..0.30) & Finite Sample Estimation ===")
    eta_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    sample_modes = [("Oracle", None), ("Fitted_N500", 500), ("Fitted_N2000", 2000), ("Fitted_N5000", 5000)]
    rq2a_rows = []

    for mode_name, n_fit in sample_modes:
        for eta in eta_grid:
            auc_rand_list, auc_rswap_list, auc_aswap_list, val_mean_list, rswap_mean_list = [], [], [], [], []
            for r in range(N_REPS):
                gt = gts[r]
                if n_fit is None:
                    scm = OracleNoisyORSCM(gt, eta=eta, use_noisy_or=True)
                else:
                    X_obs = sample_observational_data(gt, n_samples=n_fit, eta=eta, seed=500 + r * 31 + int(eta * 100), use_noisy_or=True)
                    scm = FastBinarySCM(gt.G, gt.nodes).fit(X_obs)

                sv = score_s_str_synthetic(scm, cohorts_all[r]["Valid"]["X"], gt.nodes, gt.x_nominal, baseline="nominal", scope="tiered_chain_geom")
                sr = score_s_str_synthetic(scm, cohorts_all[r]["Invalid_Random"]["X"], gt.nodes, gt.x_nominal, baseline="nominal", scope="tiered_chain_geom")
                srs = score_s_str_synthetic(scm, cohorts_all[r]["Invalid_ResultSwap"]["X"], gt.nodes, gt.x_nominal, baseline="nominal", scope="tiered_chain_geom")
                sas = score_s_str_synthetic(scm, cohorts_all[r]["Invalid_AnomalySwap"]["X"], gt.nodes, gt.x_nominal, baseline="nominal", scope="tiered_chain_geom")

                auc_rand_list.append(safe_auroc(sv, sr))
                auc_rswap_list.append(safe_auroc(sv, srs))
                auc_aswap_list.append(safe_auroc(sv, sas))
                val_mean_list.append(float(sv.mean()))
                rswap_mean_list.append(float(srs.mean()))

            row = {
                "scm_mode": mode_name,
                "n_fit": n_fit if n_fit is not None else -1,
                "eta": eta,
                "valid_s_str_mean": round(float(np.mean(val_mean_list)), 4),
                "rswap_s_str_mean": round(float(np.mean(rswap_mean_list)), 4),
                "auroc_vs_random_mean": round(float(np.mean(auc_rand_list)), 4),
                "auroc_vs_random_std": round(float(np.std(auc_rand_list)), 4),
                "auroc_vs_rswap_mean": round(float(np.mean(auc_rswap_list)), 4),
                "auroc_vs_rswap_std": round(float(np.std(auc_rswap_list)), 4),
                "auroc_vs_aswap_mean": round(float(np.mean(auc_aswap_list)), 4),
                "auroc_vs_aswap_std": round(float(np.std(auc_aswap_list)), 4),
            }
            rq2a_rows.append(row)
        print(
            f"  {mode_name:<12} | eta=0.00 -> Valid={rq2a_rows[-7]['valid_s_str_mean']:.3f}, AUROC(RSwap)={rq2a_rows[-7]['auroc_vs_rswap_mean']:.4f} | "
            f"eta=0.10 -> Valid={rq2a_rows[-5]['valid_s_str_mean']:.3f}, AUROC(RSwap)={rq2a_rows[-5]['auroc_vs_rswap_mean']:.4f} | "
            f"eta=0.20 -> Valid={rq2a_rows[-3]['valid_s_str_mean']:.3f}, AUROC(RSwap)={rq2a_rows[-3]['auroc_vs_rswap_mean']:.4f} | "
            f"eta=0.30 -> Valid={rq2a_rows[-1]['valid_s_str_mean']:.3f}, AUROC(RSwap)={rq2a_rows[-1]['auroc_vs_rswap_mean']:.4f}"
        )

    df_rq2a = pd.DataFrame(rq2a_rows)
    df_rq2a.to_csv(os.path.join(OUT_DIR, "rq2a_probabilistic_noise.csv"), index=False)

    # ==================================================================
    # RQ2b: Controlled Structural Misspecification of the DAG (eta=0.05, N=3000)
    # ==================================================================
    print("\n=== RQ2b: Structural Misspecification Stress Tests (anchored at 0% = Ideal DAG, eta=0.05, N=3000) ===")
    ETA_BASE = 0.05
    N_BASE = 3000
    X_obs_base = [
        sample_observational_data(gts[r], n_samples=N_BASE, eta=ETA_BASE, seed=700 + r, use_noisy_or=True)
        for r in range(N_REPS)
    ]

    misspec_specs = [
        ("edge_deletion", [0.0, 0.10, 0.20, 0.30, 0.50]),
        ("edge_addition", [0.0, 0.10, 0.25, 0.50, 1.00]),
        ("edge_reversal", [0.0, 0.10, 0.20, 0.30, 0.50]),
        ("unobserved_confounders", [0, 1, 2, 4]),
    ]
    rq2b_rows = []

    for mtype, levels in misspec_specs:
        print(f"  -- {mtype} --")
        for lvl in levels:
            metrics_rep = []
            for r in range(N_REPS):
                gt = gts[r]
                if mtype == "edge_deletion":
                    G_cor = corrupt_dag_delete(gt.G, float(lvl), seed=800 + r)
                elif mtype == "edge_addition":
                    G_cor = corrupt_dag_add(gt.G, float(lvl), seed=800 + r)
                elif mtype == "edge_reversal":
                    G_cor = corrupt_dag_reverse(gt.G, float(lvl), seed=800 + r)
                elif mtype == "unobserved_confounders":
                    G_cor, _ = corrupt_dag_confounders(gt.G, int(lvl))
                else:
                    raise ValueError(mtype)

                scm = FastBinarySCM(G_cor, gt.nodes).fit(X_obs_base[r])
                sv_str, sv_nar, sv_ccs = score_cohort_full(scm, G_cor, cohorts_all[r]["Valid"], gt.nodes, gt.x_nominal)
                sr_str, sr_nar, sr_ccs = score_cohort_full(scm, G_cor, cohorts_all[r]["Invalid_Random"], gt.nodes, gt.x_nominal)
                srs_str, _, srs_ccs = score_cohort_full(scm, G_cor, cohorts_all[r]["Invalid_ResultSwap"], gt.nodes, gt.x_nominal)
                sas_str, _, sas_ccs = score_cohort_full(scm, G_cor, cohorts_all[r]["Invalid_AnomalySwap"], gt.nodes, gt.x_nominal)
                _, sni_nar, sni_ccs = score_cohort_full(scm, G_cor, cohorts_all[r]["Invalid_NarrativeInverted"], gt.nodes, gt.x_nominal)

                rec_m = graph_recovery_metrics(gt.G, G_cor)
                metrics_rep.append(
                    {
                        "shd": rec_m["shd"],
                        "edge_f1": rec_m["edge_f1"],
                        "s_str_valid": float(sv_str.mean()),
                        "s_nar_valid": float(np.nanmean(sv_nar)),
                        "ccs_valid": float(sv_ccs.mean()),
                        "s_str_auc_rand": safe_auroc(sv_str, sr_str),
                        "s_str_auc_rswap": safe_auroc(sv_str, srs_str),
                        "s_str_auc_aswap": safe_auroc(sv_str, sas_str),
                        "s_nar_auc_rand": safe_auroc(sv_nar, sr_nar),
                        "s_nar_auc_narinv": safe_auroc(sv_nar, sni_nar),
                        "ccs_auc_rand": safe_auroc(sv_ccs, sr_ccs),
                        "ccs_auc_rswap": safe_auroc(sv_ccs, srs_ccs),
                        "ccs_auc_aswap": safe_auroc(sv_ccs, sas_ccs),
                        "ccs_auc_narinv": safe_auroc(sv_ccs, sni_ccs),
                    }
                )

            row = {"misspec_type": mtype, "level": float(lvl)}
            for k in metrics_rep[0].keys():
                vals = [m[k] for m in metrics_rep]
                row[f"{k}_mean"] = round(float(np.nanmean(vals)), 4)
                row[f"{k}_std"] = round(float(np.nanstd(vals)), 4)
            rq2b_rows.append(row)
            print(
                f"    lvl={lvl:<4} | SHD={row['shd_mean']:4.1f} EdgeF1={row['edge_f1_mean']:.3f} || "
                f"S_str AUROC(RSwap/ASwap)={row['s_str_auc_rswap_mean']:.3f}/{row['s_str_auc_aswap_mean']:.3f} | "
                f"S_nar AUROC(Rand/NarInv)={row['s_nar_auc_rand_mean']:.3f}/{row['s_nar_auc_narinv_mean']:.3f} | "
                f"CCS AUROC(Rand/RSwap/NarInv)={row['ccs_auc_rand_mean']:.3f}/{row['ccs_auc_rswap_mean']:.3f}/{row['ccs_auc_narinv_mean']:.3f}"
            )

    df_rq2b = pd.DataFrame(rq2b_rows)
    df_rq2b.to_csv(os.path.join(OUT_DIR, "rq2b_structural_misspecification.csv"), index=False)

    # ==================================================================
    # RQ2c: End-to-End Causal Discovery on Synthetic Data
    #       Oracle DAG vs DAGMA-Linear+Bias (Point 2 winner) vs DAGMA-Linear (no bias)
    # ==================================================================
    print("\n=== RQ2c: End-to-End Synthetic Causal Discovery (Oracle vs DAGMA-Linear+Bias vs Legacy DAGMA-Linear) ===")
    rq2c_rows = []
    for dag_mode in ["Oracle_DAG", "DAGMA_Linear_Bias", "DAGMA_Linear_NoBias"]:
        rep_metrics = []
        for r in range(N_REPS):
            gt = gts[r]
            if dag_mode == "Oracle_DAG":
                G_use = gt.G
            elif dag_mode == "DAGMA_Linear_Bias":
                G_use = _dagma_synthetic_tiered(X_obs_base[r], gt.nodes, biased=True, w_threshold=0.35)
            else:
                G_use = _dagma_synthetic_tiered(X_obs_base[r], gt.nodes, biased=False, w_threshold=0.25)

            scm = FastBinarySCM(G_use, gt.nodes).fit(X_obs_base[r])
            sv_str, sv_nar, sv_ccs = score_cohort_full(scm, G_use, cohorts_all[r]["Valid"], gt.nodes, gt.x_nominal)
            sr_str, sr_nar, sr_ccs = score_cohort_full(scm, G_use, cohorts_all[r]["Invalid_Random"], gt.nodes, gt.x_nominal)
            srs_str, _, srs_ccs = score_cohort_full(scm, G_use, cohorts_all[r]["Invalid_ResultSwap"], gt.nodes, gt.x_nominal)
            sas_str, _, sas_ccs = score_cohort_full(scm, G_use, cohorts_all[r]["Invalid_AnomalySwap"], gt.nodes, gt.x_nominal)
            _, sni_nar, sni_ccs = score_cohort_full(scm, G_use, cohorts_all[r]["Invalid_NarrativeInverted"], gt.nodes, gt.x_nominal)
            rec_m = graph_recovery_metrics(gt.G, G_use)

            rep_metrics.append(
                {
                    "n_hat_edges": rec_m["n_hat_edges"],
                    "precision": rec_m["precision"],
                    "recall": rec_m["recall"],
                    "edge_f1": rec_m["edge_f1"],
                    "shd": rec_m["shd"],
                    "s_str_auc_rand": safe_auroc(sv_str, sr_str),
                    "s_str_auc_rswap": safe_auroc(sv_str, srs_str),
                    "s_str_auc_aswap": safe_auroc(sv_str, sas_str),
                    "s_nar_auc_rand": safe_auroc(sv_nar, sr_nar),
                    "s_nar_auc_narinv": safe_auroc(sv_nar, sni_nar),
                    "ccs_auc_rand": safe_auroc(sv_ccs, sr_ccs),
                    "ccs_auc_rswap": safe_auroc(sv_ccs, srs_ccs),
                    "ccs_auc_aswap": safe_auroc(sv_ccs, sas_ccs),
                    "ccs_auc_narinv": safe_auroc(sv_ccs, sni_ccs),
                }
            )
        row = {"dag_source": dag_mode}
        for k in rep_metrics[0].keys():
            vals = [m[k] for m in rep_metrics]
            row[f"{k}_mean"] = round(float(np.nanmean(vals)), 4)
            row[f"{k}_std"] = round(float(np.nanstd(vals)), 4)
        rq2c_rows.append(row)
        print(
            f"  {dag_mode:<20} | Edges={row['n_hat_edges_mean']:4.1f} F1={row['edge_f1_mean']:.3f} SHD={row['shd_mean']:4.1f} || "
            f"S_str(RSwap/ASwap)={row['s_str_auc_rswap_mean']:.4f}/{row['s_str_auc_aswap_mean']:.4f} | "
            f"S_nar(Rand/NarInv)={row['s_nar_auc_rand_mean']:.4f}/{row['s_nar_auc_narinv_mean']:.4f} | "
            f"CCS(Rand/RSwap/ASwap/NarInv)={row['ccs_auc_rand_mean']:.4f}/{row['ccs_auc_rswap_mean']:.4f}/{row['ccs_auc_aswap_mean']:.4f}/{row['ccs_auc_narinv_mean']:.4f}"
        )

    df_rq2c = pd.DataFrame(rq2c_rows)
    df_rq2c.to_csv(os.path.join(OUT_DIR, "rq2c_end_to_end_discovery.csv"), index=False)

    # Save summary JSON
    summary = {
        "n_reps": N_REPS,
        "n_eval_per_cohort": N_EVAL_PER_COHORT,
        "rq0_ideal_anchor": rq0_rows,
        "rq2c_end_to_end": rq2c_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "rq0_rq2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ==================================================================
    # Publication-ready 2x3 Figure (RQ2a noise + RQ2b 4 misspecifications + RQ2c discovery)
    # ==================================================================
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))

    # Panel (0,0): RQ2a Probabilistic Noise — Score Magnitude Decay (Oracle vs Finite Sample N)
    ax = axes[0, 0]
    for mode_name, ls, col in [
        ("Oracle", "--", "#222222"),
        ("Fitted_N5000", "-", "#1f77b4"),
        ("Fitted_N2000", "-", "#2ca02c"),
        ("Fitted_N500", "-", "#d62728"),
    ]:
        sub = df_rq2a[df_rq2a["scm_mode"] == mode_name]
        ax.plot(sub["eta"], sub["valid_s_str_mean"], marker="o", linestyle=ls, color=col, label=f"{mode_name} (Valid)")
    sub_rs = df_rq2a[df_rq2a["scm_mode"] == "Fitted_N2000"]
    ax.plot(sub_rs["eta"], sub_rs["rswap_s_str_mean"], marker="x", linestyle=":", color="#7f7f7f", label="Result-Swap (N=2000)")
    ax.set_title("RQ2a: Mechanism Noise $\\eta$ (No 0.5 Artifact)")
    ax.set_xlabel("Symmetric Bit-Flip Noise $\\eta$ (0 = Ideal)")
    ax.set_ylabel("Mean Structural Score ($S_{str}$)")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panels (0,1), (0,2), (1,0), (1,1): RQ2b 4 Structural Misspecification Axes
    panel_specs = [
        (axes[0, 1], "edge_deletion", "RQ2b-1: Edge Deletion (False Negatives)", "Fraction of True Edges Deleted"),
        (axes[0, 2], "edge_addition", "RQ2b-2: Spurious Edge Addition (FP)", "Spurious Edges Added (× |E|)"),
        (axes[1, 0], "edge_reversal", "RQ2b-3: Edge Reversal", "Fraction of Edges Reversed"),
        (axes[1, 1], "unobserved_confounders", "RQ2b-4: Unobserved Confounders", "# Hidden Shared Causes (Tier 1)"),
    ]
    for ax_p, mtype, title, xlabel in panel_specs:
        sub = df_rq2b[df_rq2b["misspec_type"] == mtype]
        ax_p.plot(sub["level"], sub["s_str_auc_rswap_mean"], marker="o", color="#1f77b4", label="$S_{str}$ vs Result-Swap")
        ax_p.plot(sub["level"], sub["s_nar_auc_narinv_mean"], marker="s", color="#d62728", label="$S_{nar}$ vs Nar-Inverted")
        ax_p.plot(sub["level"], sub["ccs_auc_rand_mean"], marker="^", color="#2ca02c", label="CCS vs Random")
        ax_p.plot(sub["level"], sub["ccs_auc_rswap_mean"], marker="d", linestyle="--", color="#9467bd", label="CCS vs Result-Swap")
        ax_p.set_title(title)
        ax_p.set_xlabel(xlabel)
        ax_p.set_ylabel("AUROC")
        ax_p.set_ylim(0.45, 1.03)
        ax_p.grid(alpha=0.3)
        ax_p.legend(fontsize=7.5, loc="lower left")

    # Panel (1,2): RQ2c End-to-End Discovery Bar Chart
    ax = axes[1, 2]
    x_pos = np.arange(3)
    width = 0.25
    metrics_bar = [
        ("edge_f1_mean", "DAG Edge F1", "#7f7f7f"),
        ("s_str_auc_rswap_mean", "$S_{str}$ AUROC (RSwap)", "#1f77b4"),
        ("s_nar_auc_narinv_mean", "$S_{nar}$ AUROC (NarInv)", "#d62728"),
    ]
    for offset, (col_m, lbl, col_c) in zip([-width, 0.0, width], metrics_bar):
        vals = [float(df_rq2c[df_rq2c["dag_source"] == m][col_m].iloc[0]) for m in ["Oracle_DAG", "DAGMA_Linear_Bias", "DAGMA_Linear_NoBias"]]
        ax.bar(x_pos + offset, vals, width=width, label=lbl, color=col_c, alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Oracle\nDAG", "DAGMA-Lin\n+Bias (v2)", "DAGMA-Lin\nNoBias (old)"], fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score / AUROC")
    ax.set_title("RQ2c: End-to-End Discovery Impact")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rq2_stress_tests.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "rq2_stress_tests.png"), dpi=160)
    plt.close()

    print(f"\nPoint 5 (RQ0 + RQ2) finished in {time.time() - t0:.1f}s. Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
