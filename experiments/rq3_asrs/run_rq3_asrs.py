"""
Point 6 — Comprehensive RQ3 ASRS Evaluation Suite (addresses R3.1, R1.5, R1.3, R3.3, R3.4).

Evaluates on ALL N = 941 operational test events in ASRS_test (zero leakage, fit strictly on ASRS_train):
  - Part A: Head-to-Head Benchmark across 5 Negative Cohorts of Increasing Difficulty:
      1. Random                   (legacy baseline)
      2. NearValid_CrossMix       (Tier 0-1 from real event i + Tier 2-3 from real event j)
      3. HardNeg_AnomalySwap      (incompatible intermediate Tier-2 anomalies)
      4. HardNeg_ResultSwap       (incompatible Tier-3 operational outcome)
      5. HardNeg_SingleCausalFlip (minimal near-valid perturbation: 1-2 active causal drivers flipped)
      Compares:
        * Old CCS (DAGMA-Linear NoBias + direct_all_ancestors + all_zero)
        * Old Formula on New DAG (DAGMA-Linear+Bias + direct_all_ancestors + all_zero)
        * New CCS v2 (DAGMA-Linear+Bias + tiered_chain_geom + nominal) [Recommended]
        * New CCS v2 (DAGMA-Linear+Bias + tiered_chain_geom + marginal_norm)
        * Non-causal correlational baselines: Corr_LogReg, Corr_LogReg_Lift, Corr_HGB_Lift, Corr_PMI
  - Part B: DAG Constraint & Discovery Algorithm Ablation directly on RQ3 (R1.5):
      DAGMA-Linear+Bias (tiered vs minimal_old vs unconstrained), DAGMA-Linear NoBias (tiered vs unconstrained),
      DirectLiNGAM (tiered), BOSS-BIC (tiered).
  - Part C: Stratified Monotonicity Study (N=200 events x 5 reps, p in {0.0..0.5}):
      Compares Targeted Causal perturbations (Tier 1-2 causal parents) vs Random All-Groups (legacy)
      vs Irrelevant Metadata Control (Tier-0 crew/operator metadata), for both New CCS v2 and Old CCS.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ranksums, spearmanr, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../ccs_formulation")))

from algorithms import run_dagma_linear_biased
from causal_tiers import get_macro_group, get_tier, load_asrs_splits
from ccs_variants import BootstrapSCMEnsemble, build_nominal_event_vector

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    # Fast O((n+m) log(n+m)) rank-based exact Cliff's delta for N=941
    from scipy.stats import mannwhitneyu
    u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * u_stat / (len(x) * len(y)) - 1.0)


def eval_separation(pos: np.ndarray, neg: np.ndarray) -> Dict[str, Any]:
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    return {
        "real_mean": round(float(pos.mean()), 4),
        "real_std": round(float(pos.std()), 4),
        "neg_mean": round(float(neg.mean()), 4),
        "neg_std": round(float(neg.std()), 4),
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "cliffs_delta": round(cliffs_delta(pos, neg), 4),
        "p_value": float(ranksums(pos, neg).pvalue),
    }


# ---------------------------------------------------------------------------
# 5 Negative Cohort Generators on Full Operational ASRS_test (N = 941)
# ---------------------------------------------------------------------------
def build_rq3_cohorts(
    X_real: np.ndarray,
    nodes: List[str],
    G_ref: nx.DiGraph,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    N, d = X_real.shape
    node_to_idx = {c: i for i, c in enumerate(nodes)}
    tiers = np.array([get_tier(c) for c in nodes], dtype=int)

    macro_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(nodes):
        macro_to_idx[get_macro_group(c)].append(i)

    res_idx = [i for i, c in enumerate(nodes) if tiers[i] == 3]
    anom_idx = [i for i, c in enumerate(nodes) if tiers[i] == 2]
    t01_idx = [i for i in range(d) if tiers[i] in (0, 1)]
    t23_idx = [i for i in range(d) if tiers[i] in (2, 3)]

    # 1. Random (macro-cardinality matched)
    X_rand = np.zeros_like(X_real)
    for i in range(N):
        for m, idxs in macro_to_idx.items():
            k = int(X_real[rng.integers(0, N), idxs].sum())
            if m == "Result" and k == 0:
                k = 1
            if k > 0:
                X_rand[i, rng.choice(idxs, size=min(k, len(idxs)), replace=False)] = 1.0

    # 2. NearValid_CrossMix: Tier 0-1 of real event i + Tier 2-3 of a mismatched real event j
    X_xmix = X_real.copy()
    for i in range(N):
        act_t23_i = set(j for j in t23_idx if X_real[i, j] == 1.0)
        best_j = int((i + 1 + rng.integers(0, N - 1)) % N)
        # Try up to 15 candidates to find one with disjoint/minimal overlap in Tier 2-3
        best_ov = 999
        for _ in range(15):
            cand = int(rng.integers(0, N))
            if cand == i:
                continue
            act_t23_c = set(j for j in t23_idx if X_real[cand, j] == 1.0)
            ov = len(act_t23_i & act_t23_c)
            if ov < best_ov:
                best_ov = ov
                best_j = cand
                if ov == 0:
                    break
        X_xmix[i, t23_idx] = X_real[best_j, t23_idx]

    # 3. HardNeg_AnomalySwap: keep Tier 0, 1, 3 identical; swap active Tier 2 Anomalies
    X_aswap = X_real.copy()
    for i in range(N):
        act_a = [j for j in anom_idx if X_real[i, j] == 1.0]
        inact_a = [j for j in anom_idx if X_real[i, j] == 0.0]
        if act_a and inact_a:
            X_aswap[i, anom_idx] = 0.0
            X_aswap[i, rng.choice(inact_a, size=min(len(act_a), len(inact_a)), replace=False)] = 1.0

    # 4. HardNeg_ResultSwap: keep Tier 0, 1, 2 identical; swap active Tier 3 Results
    X_rswap = X_real.copy()
    for i in range(N):
        act_r = [j for j in res_idx if X_real[i, j] == 1.0]
        inact_r = [j for j in res_idx if X_real[i, j] == 0.0]
        if act_r and inact_r:
            X_rswap[i, res_idx] = 0.0
            X_rswap[i, rng.choice(inact_r, size=min(len(act_r), len(inact_r)), replace=False)] = 1.0

    # 5. HardNeg_SingleCausalFlip: minimal near-valid perturbation — turn off 2 active causal
    #    parents (Tier 1-2) of active Results and replace each with an inactive variable in same macro group
    X_sflip = X_real.copy()
    for i in range(N):
        act_res_nodes = [nodes[j] for j in res_idx if X_real[i, j] == 1.0]
        active_parents = set()
        for rn in act_res_nodes:
            for p in G_ref.predecessors(rn):
                pj = node_to_idx[p]
                if tiers[pj] in (1, 2) and X_real[i, pj] == 1.0:
                    active_parents.add(pj)
        # Fallback to any active Tier 1-2 node if none directly in G_ref
        if not active_parents:
            active_parents = {j for j in range(d) if tiers[j] in (1, 2) and X_real[i, j] == 1.0}
        cand_list = sorted(active_parents)
        if cand_list:
            k_flip = min(2, len(cand_list))
            chosen = rng.choice(cand_list, size=k_flip, replace=False)
            for pj in chosen:
                X_sflip[i, pj] = 0.0
                mg = get_macro_group(nodes[pj])
                inact_same = [k for k in macro_to_idx[mg] if X_sflip[i, k] == 0.0 and k != pj]
                if inact_same:
                    X_sflip[i, int(rng.choice(inact_same))] = 1.0

    return {
        "Random": X_rand,
        "NearValid_CrossMix": X_xmix,
        "HardNeg_AnomalySwap": X_aswap,
        "HardNeg_ResultSwap": X_rswap,
        "HardNeg_SingleCausalFlip": X_sflip,
    }


# ---------------------------------------------------------------------------
# Non-Causal Correlational Baselines (fit strictly on ASRS_train)
# ---------------------------------------------------------------------------
class NonCausalBaselines:
    """
    Fit 4 non-causal correlational/predictive baselines strictly on ASRS_train:
      1. Corr_LogReg      : flat LogisticRegression P(Y_k = 1 | X_{Tier 0-2})
      2. Corr_LogReg_Lift : positive base-rate normalized lift of flat LogisticRegression
      3. Corr_HGB_Lift    : HistGradientBoostingClassifier (non-linear ML) normalized lift
      4. Corr_PMI         : average positive Pointwise Mutual Information between active descriptors and active Results
    """

    def __init__(self, nodes: List[str]):
        self.nodes = list(nodes)
        self.tiers = np.array([get_tier(c) for c in nodes], dtype=int)
        self.desc_idx = [i for i in range(len(nodes)) if self.tiers[i] < 3]
        self.res_idx = [i for i in range(len(nodes)) if self.tiers[i] == 3]
        self.lr_models: Dict[int, LogisticRegression] = {}
        self.hgb_models: Dict[int, HistGradientBoostingClassifier] = {}
        self.base_rates: Dict[int, float] = {}
        self.pmi_mat: np.ndarray = np.zeros((len(self.desc_idx), len(self.res_idx)), dtype=np.float64)

    def fit(self, X_train: np.ndarray) -> "NonCausalBaselines":
        X_desc = X_train[:, self.desc_idx]
        N = len(X_train)
        p_desc = np.clip(X_desc.mean(axis=0), 1e-6, 1.0)

        for k_pos, r_j in enumerate(self.res_idx):
            y = X_train[:, r_j].astype(int)
            p_y = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
            self.base_rates[r_j] = p_y

            lr = LogisticRegression(C=1.0, max_iter=400, solver="lbfgs")
            lr.fit(X_desc, y)
            self.lr_models[r_j] = lr

            hgb = HistGradientBoostingClassifier(
                max_iter=120, max_depth=4, learning_rate=0.06, min_samples_leaf=20, random_state=SEED
            )
            hgb.fit(X_desc, y)
            self.hgb_models[r_j] = hgb

            # Positive PMI between each descriptor and Result r_j
            p_joint = (X_desc.T @ y + 0.5) / (N + 1.0)
            pmi = np.log2(p_joint / (p_desc * p_y))
            self.pmi_mat[:, k_pos] = np.maximum(0.0, pmi)
        return self

    def score_all(self, X_events: np.ndarray) -> Dict[str, np.ndarray]:
        N = len(X_events)
        X_desc = X_events[:, self.desc_idx]
        s_lr_raw = np.zeros(N, dtype=np.float64)
        s_lr_lift = np.zeros(N, dtype=np.float64)
        s_hgb_lift = np.zeros(N, dtype=np.float64)
        s_pmi = np.zeros(N, dtype=np.float64)

        lr_probs = {r_j: self.lr_models[r_j].predict_proba(X_desc)[:, 1] for r_j in self.res_idx}
        hgb_probs = {r_j: self.hgb_models[r_j].predict_proba(X_desc)[:, 1] for r_j in self.res_idx}

        # Precompute PMI matrix product: for each event & result, average positive PMI over active descriptors
        act_desc_cnt = np.maximum(1.0, X_desc.sum(axis=1, keepdims=True))
        pmi_per_res = (X_desc @ self.pmi_mat) / act_desc_cnt  # (N, n_res)

        for i in range(N):
            act_r = [(k_pos, r_j) for k_pos, r_j in enumerate(self.res_idx) if X_events[i, r_j] == 1.0]
            if not act_r:
                continue
            vals_lr, vals_lrl, vals_hgb, vals_pmi = [], [], [], []
            for k_pos, r_j in act_r:
                p_base = self.base_rates[r_j]
                p_lr = float(lr_probs[r_j][i])
                p_h = float(hgb_probs[r_j][i])
                vals_lr.append(p_lr)
                vals_lrl.append(max(0.0, p_lr - p_base) / max(1e-6, 1.0 - p_base))
                vals_hgb.append(max(0.0, p_h - p_base) / max(1e-6, 1.0 - p_base))
                vals_pmi.append(float(pmi_per_res[i, k_pos]))
            s_lr_raw[i] = float(np.mean(vals_lr))
            s_lr_lift[i] = float(np.mean(vals_lrl))
            s_hgb_lift[i] = float(np.mean(vals_hgb))
            s_pmi[i] = float(np.mean(vals_pmi))

        return {
            "Corr_LogReg_Raw": s_lr_raw,
            "Corr_LogReg_Lift": s_lr_lift,
            "Corr_HGB_Lift": s_hgb_lift,
            "Corr_PMI": s_pmi,
        }


# ---------------------------------------------------------------------------
# Part C: Stratified Monotonicity Perturbation Operators
# ---------------------------------------------------------------------------
def perturb_event_regime(
    x_row: np.ndarray,
    p: float,
    regime: str,
    nodes: List[str],
    tiers: np.ndarray,
    macro_to_idx: Dict[str, List[int]],
    G_ref: nx.DiGraph,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Perturb a real event vector x_row at fraction p in [0.0, 0.5] under 3 regimes:
      - 'Targeted_Causal':          perturb fraction p of active Tier 1-2 causal drivers (and/or direct parents of active Results)
      - 'Random_AllGroups':         legacy protocol — perturb fraction p of all active macro-groups uniformly
      - 'Irrelevant_Metadata_Only': control — perturb fraction p of Tier-0 benign metadata groups
                                    (Qualification, Function, Aircraft Operator, Mission, Route In Use)
    """
    if p <= 1e-6:
        return x_row.copy()

    x = x_row.copy()
    d = len(nodes)
    node_to_idx = {c: i for i, c in enumerate(nodes)}

    if regime == "Targeted_Causal":
        # Active Tier 1 & Tier 2 nodes (causal drivers & intermediate anomalies)
        act_causal = [j for j in range(d) if tiers[j] in (1, 2) and x[j] == 1.0]
        if not act_causal:
            return x
        # Prioritize direct parents of active Results/Anomalies first
        act_res = [nodes[j] for j in range(d) if tiers[j] == 3 and x[j] == 1.0]
        direct_pa = {node_to_idx[u] for r in act_res for u in G_ref.predecessors(r) if u in node_to_idx and x[node_to_idx[u]] == 1.0}
        ordered = sorted(act_causal, key=lambda j: (0 if j in direct_pa else 1, rng.random()))
        k = max(1, int(round(p * len(ordered))))
        for j in ordered[:k]:
            x[j] = 0.0
            mg = get_macro_group(nodes[j])
            inact = [m for m in macro_to_idx[mg] if x[m] == 0.0 and m != j]
            if inact:
                x[int(rng.choice(inact))] = 1.0
        return x

    elif regime == "Random_AllGroups":
        act_by_group: Dict[str, List[int]] = defaultdict(list)
        for j in range(d):
            if x[j] == 1.0:
                act_by_group[get_macro_group(nodes[j])].append(j)
        groups = list(act_by_group.keys())
        if not groups:
            return x
        k = max(1, int(round(p * len(groups))))
        chosen_g = rng.choice(groups, size=min(k, len(groups)), replace=False)
        for g in chosen_g:
            j = int(rng.choice(act_by_group[str(g)]))
            inact = [m for m in macro_to_idx[str(g)] if x[m] == 0.0 and m != j]
            # Never erase the last active Result to avoid empty target set
            if str(g) == "Result" and len(act_by_group["Result"]) == 1 and not inact:
                continue
            x[j] = 0.0
            if inact:
                x[int(rng.choice(inact))] = 1.0
        return x

    elif regime == "Irrelevant_Metadata_Only":
        meta_groups = {"Qualification", "Function", "Aircraft Operator", "Mission", "Route In Use"}
        act_by_group = defaultdict(list)
        for j in range(d):
            if x[j] == 1.0 and get_macro_group(nodes[j]) in meta_groups:
                act_by_group[get_macro_group(nodes[j])].append(j)
        groups = list(act_by_group.keys())
        if not groups:
            return x
        k = max(1, int(round(p * len(groups))))
        chosen_g = rng.choice(groups, size=min(k, len(groups)), replace=False)
        for g in chosen_g:
            j = int(rng.choice(act_by_group[str(g)]))
            x[j] = 0.0
            inact = [m for m in macro_to_idx[str(g)] if x[m] == 0.0 and m != j]
            if inact:
                x[int(rng.choice(inact))] = 1.0
        return x

    raise ValueError(f"Unknown regime: {regime}")


def main():
    t0 = time.time()
    df_tr, df_te, nodes = load_asrs_splits(
        train_path="../../data/datasets/ASRS_train.csv",
        test_path="../../data/datasets/ASRS_test.csv",
        include_primary_problem=False,
    )
    tiers = np.array([get_tier(c) for c in nodes], dtype=int)
    res_cols = [c for c in nodes if c.startswith("Result.")]

    X_tr = df_tr[nodes].to_numpy(dtype=np.float64)
    df_te_op = df_te[df_te[res_cols].sum(axis=1) > 0].reset_index(drop=True)
    X_real = df_te_op[nodes].to_numpy(dtype=np.float64)
    x_nom, _ = build_nominal_event_vector(nodes, df_tr)

    print(f"Loaded ASRS_train ({X_tr.shape}) and ALL operational ASRS_test events ({X_real.shape}) [zero leakage]")

    # Load saved DAGs from Point 2
    G_v2_tiered = nx.read_gml("../causal_discovery/outputs/dagma_biased_diagnostics/dag_dagma_biased_tiered.gml")
    G_old_tiered = nx.read_gml("../causal_discovery/outputs/benchmark/graphs/DAGMA-Linear.gml")
    G_old_unconst = nx.read_gml("../causal_discovery/outputs/dagma_diagnostics/dag_unconstrained_no_pp.gml")
    G_lingam = nx.read_gml("../causal_discovery/outputs/benchmark/graphs/DirectLiNGAM.gml")
    G_boss = nx.read_gml("../causal_discovery/outputs/benchmark/graphs/BOSS-BIC.gml")

    # Also build DAGMA-Linear+Bias unconstrained & minimal_old (~4s total on GPU!) for clean R1.5 constraint ablation
    print("Running DAGMA-Linear+Bias (unconstrained & minimal_old) for R1.5 constraint ablation...")
    G_v2_unconst, _, _ = run_dagma_linear_biased(X_tr, nodes, mode="unconstrained", w_threshold=0.2, lambda1=0.005)
    G_v2_minold, _, _ = run_dagma_linear_biased(X_tr, nodes, mode="minimal_old", w_threshold=0.2, lambda1=0.005)
    print(
        f"  DAG edges: v2_tiered={G_v2_tiered.number_of_edges()}, v2_minold={G_v2_minold.number_of_edges()}, "
        f"v2_unconst={G_v2_unconst.number_of_edges()}, old_tiered={G_old_tiered.number_of_edges()}, "
        f"lingam={G_lingam.number_of_edges()}, boss={G_boss.number_of_edges()}"
    )

    # Build the 5 negative cohorts (N = 941 each)
    cohorts = build_rq3_cohorts(X_real, nodes, G_v2_tiered, seed=SEED)
    cohort_names = ["Random", "NearValid_CrossMix", "HardNeg_AnomalySwap", "HardNeg_ResultSwap", "HardNeg_SingleCausalFlip"]

    # ==================================================================
    # PART A: Head-to-Head Benchmark (Old CCS vs New CCS v2 vs Correlational Baselines)
    # ==================================================================
    print(f"\n=== PART A: Full ASRS_test (N={len(X_real)}) Head-to-Head Benchmark across 5 Negative Cohorts ===")
    ens_v2 = BootstrapSCMEnsemble(G_v2_tiered, nodes, n_bootstrap=25, seed=SEED).fit(X_tr)
    ens_old = BootstrapSCMEnsemble(G_old_tiered, nodes, n_bootstrap=25, seed=SEED).fit(X_tr)

    # Fit non-causal correlational baselines strictly on ASRS_train
    print("Fitting non-causal correlational baselines (LogReg, HGB, PMI) on ASRS_train...")
    corr_baselines = NonCausalBaselines(nodes).fit(X_tr)

    method_scores: Dict[str, Dict[str, np.ndarray]] = {}

    def _eval_causal_method(name: str, ensemble: BootstrapSCMEnsemble, baseline: str, scope: str, normalize: bool = False):
        out = {}
        s_r, _ = ensemble.score_events(X_real, baseline=baseline, scope=scope, x_nominal=x_nom, normalize=normalize)
        out["Real"] = s_r
        for cn in cohort_names:
            s_n, _ = ensemble.score_events(cohorts[cn], baseline=baseline, scope=scope, x_nominal=x_nom, normalize=normalize)
            out[cn] = s_n
        method_scores[name] = out

    _eval_causal_method("Old_CCS (LegacyDAG + all_zero + direct)", ens_old, "all_zero", "direct_all_ancestors")
    _eval_causal_method("Old_Formula_on_New_DAG (all_zero + direct)", ens_v2, "all_zero", "direct_all_ancestors")
    _eval_causal_method("New_CCS_v2 (NewDAG + nominal + tiered_geom)", ens_v2, "nominal", "tiered_chain_geom")
    _eval_causal_method("New_CCS_v2 (NewDAG + marginal_norm + tiered_geom)", ens_v2, "marginal", "tiered_chain_geom", normalize=True)

    # Score non-causal baselines on Real + 5 negative cohorts
    real_corr = corr_baselines.score_all(X_real)
    for bname in real_corr.keys():
        method_scores[bname] = {"Real": real_corr[bname]}
    for cn in cohort_names:
        neg_corr = corr_baselines.score_all(cohorts[cn])
        for bname in neg_corr.keys():
            method_scores[bname][cn] = neg_corr[bname]

    part_a_rows = []
    part_a_summary_table = []
    for mname, sc_dict in method_scores.items():
        s_row = {"method": mname, "real_mean": round(float(sc_dict["Real"].mean()), 4)}
        aurocs = []
        for cn in cohort_names:
            m = eval_separation(sc_dict["Real"], sc_dict[cn])
            part_a_rows.append({"method": mname, "cohort": cn, **m})
            s_row[f"auroc_{cn}"] = m["auroc"]
            s_row[f"delta_{cn}"] = m["cliffs_delta"]
            aurocs.append(m["auroc"])
        s_row["mean_auroc_5cohorts"] = round(float(np.mean(aurocs)), 4)
        part_a_summary_table.append(s_row)
        print(
            f"  {mname:<50} | Rand={s_row['auroc_Random']:.4f} | XMix={s_row['auroc_NearValid_CrossMix']:.4f} | "
            f"ASwap={s_row['auroc_HardNeg_AnomalySwap']:.4f} | RSwap={s_row['auroc_HardNeg_ResultSwap']:.4f} | "
            f"1Flip={s_row['auroc_HardNeg_SingleCausalFlip']:.4f} || Mean={s_row['mean_auroc_5cohorts']:.4f}"
        )

    df_part_a_full = pd.DataFrame(part_a_rows)
    df_part_a_sum = pd.DataFrame(part_a_summary_table)
    df_part_a_full.to_csv(os.path.join(OUT_DIR, "rq3_partA_full_metrics.csv"), index=False)
    df_part_a_sum.to_csv(os.path.join(OUT_DIR, "rq3_partA_summary_table.csv"), index=False)

    # ==================================================================
    # PART B: DAG & Domain-Constraint Ablation on RQ3 (R1.5)
    # ==================================================================
    print("\n=== PART B: DAG Discovery & Domain-Constraint Ablation on RQ3 (tiered_chain_geom + nominal) ===")
    dag_specs = [
        ("DAGMA-Linear+Bias (tiered)", G_v2_tiered, ens_v2),
        ("DAGMA-Linear+Bias (minimal_old)", G_v2_minold, None),
        ("DAGMA-Linear+Bias (unconstrained)", G_v2_unconst, None),
        ("DAGMA-Linear NoBias (tiered)", G_old_tiered, ens_old),
        ("DAGMA-Linear NoBias (unconstrained)", G_old_unconst, None),
        ("DirectLiNGAM (tiered)", G_lingam, None),
        ("BOSS-BIC (tiered)", G_boss, None),
    ]
    part_b_rows = []
    for dname, G_d, cached_ens in dag_specs:
        ens_d = cached_ens if cached_ens is not None else BootstrapSCMEnsemble(G_d, nodes, n_bootstrap=25, seed=SEED).fit(X_tr)
        s_real_d, _ = ens_d.score_events(X_real, baseline="nominal", scope="tiered_chain_geom", x_nominal=x_nom)
        row_b = {"dag_config": dname, "n_edges": int(G_d.number_of_edges()), "real_mean": round(float(s_real_d.mean()), 4)}
        aucs = []
        for cn in cohort_names:
            s_neg_d, _ = ens_d.score_events(cohorts[cn], baseline="nominal", scope="tiered_chain_geom", x_nominal=x_nom)
            m = eval_separation(s_real_d, s_neg_d)
            row_b[f"auroc_{cn}"] = m["auroc"]
            aucs.append(m["auroc"])
        row_b["mean_auroc_5cohorts"] = round(float(np.mean(aucs)), 4)
        part_b_rows.append(row_b)
        print(
            f"  {dname:<36} ({row_b['n_edges']:4d} e) | Rand={row_b['auroc_Random']:.4f} | XMix={row_b['auroc_NearValid_CrossMix']:.4f} | "
            f"ASwap={row_b['auroc_HardNeg_AnomalySwap']:.4f} | RSwap={row_b['auroc_HardNeg_ResultSwap']:.4f} | "
            f"1Flip={row_b['auroc_HardNeg_SingleCausalFlip']:.4f} || Mean={row_b['mean_auroc_5cohorts']:.4f}"
        )

    df_part_b = pd.DataFrame(part_b_rows)
    df_part_b.to_csv(os.path.join(OUT_DIR, "rq3_partB_dag_ablation.csv"), index=False)

    # ==================================================================
    # PART C: Stratified Monotonicity Study (N=200 events x 5 reps, p=0.0..0.5)
    # ==================================================================
    print("\n=== PART C: Stratified Monotonicity Study (N=200 events x 5 reps, 3 Perturbation Regimes) ===")
    N_MON = 200
    N_MON_REPS = 5
    P_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    regimes = ["Targeted_Causal", "Random_AllGroups", "Irrelevant_Metadata_Only"]
    macro_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(nodes):
        macro_to_idx[get_macro_group(c)].append(i)

    rng_mon = np.random.default_rng(SEED)
    mon_idx = rng_mon.choice(len(X_real), size=N_MON, replace=False)
    X_mon_base = X_real[mon_idx]

    mon_models = [
        ("New_CCS_v2", ens_v2, "nominal", "tiered_chain_geom"),
        ("Old_CCS", ens_old, "all_zero", "direct_all_ancestors"),
    ]

    mon_curve_rows = []
    mon_trend_rows = []

    for mlabel, ens_m, base_m, scope_m in mon_models:
        for reg in regimes:
            # Matrix of scores: (N_MON_REPS, N_MON, len(P_GRID))
            score_tensor = np.zeros((N_MON_REPS, N_MON, len(P_GRID)), dtype=np.float64)
            for rep in range(N_MON_REPS):
                r_gen = np.random.default_rng(1000 + rep * 97 + abs(hash(reg)) % 997)
                for p_i, p_val in enumerate(P_GRID):
                    X_pert = np.vstack(
                        [
                            perturb_event_regime(X_mon_base[k], p_val, reg, nodes, tiers, macro_to_idx, G_v2_tiered, r_gen)
                            for k in range(N_MON)
                        ]
                    )
                    sc, _ = ens_m.score_events(X_pert, baseline=base_m, scope=scope_m, x_nominal=x_nom)
                    score_tensor[rep, :, p_i] = sc

            # Average across reps per event: (N_MON, len(P_GRID))
            ev_means = score_tensor.mean(axis=0)
            for p_i, p_val in enumerate(P_GRID):
                vals = ev_means[:, p_i]
                mon_curve_rows.append(
                    {
                        "model": mlabel,
                        "regime": reg,
                        "p": p_val,
                        "mean": round(float(vals.mean()), 4),
                        "std": round(float(vals.std()), 4),
                        "median": round(float(np.median(vals)), 4),
                        "iqr": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 4),
                    }
                )

            # Per-event Spearman correlation across P_GRID
            rhos = []
            for k in range(N_MON):
                if np.std(ev_means[k]) > 1e-9:
                    rhos.append(float(spearmanr(P_GRID, ev_means[k]).statistic))
            drop_0_to_5 = float(ev_means[:, 0].mean() - ev_means[:, -1].mean())
            rel_drop_pct = 100.0 * drop_0_to_5 / max(1e-6, float(ev_means[:, 0].mean()))
            w_p = float(wilcoxon(ev_means[:, 0], ev_means[:, -1]).pvalue) if np.any(ev_means[:, 0] != ev_means[:, -1]) else 1.0
            cd_0_5 = cliffs_delta(ev_means[:, 0], ev_means[:, -1])
            tr_row = {
                "model": mlabel,
                "regime": reg,
                "score_p0": round(float(ev_means[:, 0].mean()), 4),
                "score_p05": round(float(ev_means[:, -1].mean()), 4),
                "abs_drop_0_to_05": round(drop_0_to_5, 4),
                "rel_drop_pct": round(rel_drop_pct, 1),
                "mean_spearman_rho": round(float(np.mean(rhos)), 4) if rhos else 0.0,
                "pct_events_neg_rho": round(100.0 * float(np.mean([r < 0 for r in rhos])), 1) if rhos else 0.0,
                "cliffs_delta_p0_vs_p05": round(cd_0_5, 4),
                "wilcoxon_p_p0_vs_p05": w_p,
            }
            mon_trend_rows.append(tr_row)
            print(
                f"  {mlabel:<10} | {reg:<25} | p=0.0->{tr_row['score_p0']:.3f} to p=0.5->{tr_row['score_p05']:.3f} "
                f"(drop={tr_row['rel_drop_pct']:+5.1f}%) | Spearman={tr_row['mean_spearman_rho']:+.3f} "
                f"({tr_row['pct_events_neg_rho']:4.1f}% neg) | Cliff's d={tr_row['cliffs_delta_p0_vs_p05']:+.3f}"
            )

    df_mon_curves = pd.DataFrame(mon_curve_rows)
    df_mon_trends = pd.DataFrame(mon_trend_rows)
    df_mon_curves.to_csv(os.path.join(OUT_DIR, "rq3_partC_monotonicity_curves.csv"), index=False)
    df_mon_trends.to_csv(os.path.join(OUT_DIR, "rq3_partC_monotonicity_trends.csv"), index=False)

    # ==================================================================
    # Publication-Ready Plots
    # ==================================================================
    # Figure 1: Head-to-Head Comparison across all 5 Negative Cohorts
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    selected_methods = [
        ("New_CCS_v2 (NewDAG + nominal + tiered_geom)", "New CCS v2 (tiered_geom + nominal)", "#1f77b4"),
        ("Old_CCS (LegacyDAG + all_zero + direct)", "Old CCS (legacy DAG + all_zero)", "#d62728"),
        ("Corr_LogReg_Lift", "Corr-LogReg (Lift, non-causal)", "#2ca02c"),
        ("Corr_HGB_Lift", "Corr-HGB (Non-linear ML, non-causal)", "#ff7f0e"),
        ("Corr_PMI", "Corr-PMI (Associative)", "#9467bd"),
    ]
    x_c = np.arange(len(cohort_names))
    w = 0.16
    for idx_m, (m_key, m_lbl, col) in enumerate(selected_methods):
        row = df_part_a_sum[df_part_a_sum["method"] == m_key].iloc[0]
        vals = [row[f"auroc_{cn}"] for cn in cohort_names]
        offset = (idx_m - 2) * w
        ax.bar(x_c + offset, vals, width=w, label=m_lbl, color=col, alpha=0.88)
    ax.set_xticks(x_c)
    ax.set_xticklabels(
        ["Random\n(Legacy)", "Cross-Event\nMix", "Anomaly-Swap\n(Tier 2)", "Result-Swap\n(Tier 3)", "Single Causal\nFlip (1-2 nodes)"],
        fontsize=9,
    )
    ax.set_ylabel("AUROC (Real ASRS_test N=941 vs Negative)")
    ax.set_title("RQ3: New CCS v2 vs Old CCS vs Non-Causal Correlational Baselines (Full ASRS_test, N=941)")
    ax.set_ylim(0.45, 1.03)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower left", ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rq3_method_comparison.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "rq3_method_comparison.png"), dpi=160)
    plt.close()

    # Figure 2: Stratified Monotonicity Curves (New CCS v2 vs Old CCS across 3 Regimes)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), sharey=True)
    reg_styles = [
        ("Targeted_Causal", "Targeted Causal Perturbation (Tier 1-2)", "#d62728", "o", "-"),
        ("Random_AllGroups", "Random All-Groups (Legacy Protocol)", "#1f77b4", "s", "--"),
        ("Irrelevant_Metadata_Only", "Irrelevant Metadata Control (Tier 0)", "#2ca02c", "^", ":"),
    ]
    for ax_m, (mlabel, title) in zip(axes, [("New_CCS_v2", "New CCS v2 (tiered_chain_geom + nominal)"), ("Old_CCS", "Old CCS (Legacy DAG + all_zero)")]):
        for reg, rlbl, col, mk, ls in reg_styles:
            sub = df_mon_curves[(df_mon_curves["model"] == mlabel) & (df_mon_curves["regime"] == reg)]
            ax_m.plot(sub["p"], sub["mean"], marker=mk, linestyle=ls, color=col, linewidth=2, label=rlbl)
            se = sub["std"] / np.sqrt(N_MON)
            ax_m.fill_between(sub["p"], sub["mean"] - 1.96 * se, sub["mean"] + 1.96 * se, color=col, alpha=0.14)
        ax_m.set_title(title)
        ax_m.set_xlabel("Perturbation Fraction $p$")
        ax_m.set_ylim(0.0, 0.45)
        ax_m.grid(alpha=0.3)
        ax_m.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Mean Structural Score ($S_{str}$)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rq3_monotonicity.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "rq3_monotonicity.png"), dpi=160)
    plt.close()

    summary = {
        "n_train": int(len(X_tr)),
        "n_test_operational": int(len(X_real)),
        "part_a_summary": part_a_summary_table,
        "part_b_dag_ablation": part_b_rows,
        "part_c_monotonicity_trends": mon_trend_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "rq3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nPoint 6 (RQ3 ASRS Suite) finished in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
