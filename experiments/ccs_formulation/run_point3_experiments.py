"""
Point 3 — Experimental Suite for S_str Formulation, Baselines, and CI Sensitivity
(addresses AE, R1.2, R1.3, R3.3, R3.4).

Evaluates:
  1. DoWhy-GCM equivalence verification (sanity check on 10 real events)
  2. Baseline diagnostics across all 26 Result.* nodes (all_zero vs marginal vs nominal)
  3. 3 Baselines x 3 Intervention Scopes (+ normalized marginal) on 4 test cohorts:
       - Real ASRS test events (with >=1 operational Result)
       - Random structured events (matching ASRS sparsity)
       - Hard Negative 1: Result-Swapped real events (near-valid, wrong outcome)
       - Hard Negative 2: Anomaly-Swapped real events (near-valid, context-anomaly mismatch)
  4. CI Sensitivity analysis: confidence_level in {0.90, 0.95, 0.99} x max_width in {0.05, 0.10, 0.20, None}
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import dowhy.gcm as gcm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import ranksums
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
from causal_tiers import get_macro_group, get_tier, load_asrs_splits
from ccs_variants import BootstrapSCMEnsemble, build_nominal_event_vector

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

DAG_PATH = "../causal_discovery/outputs/dagma_biased_diagnostics/dag_dagma_biased_tiered.gml"
N_EVAL = 150
SEED = 42


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size: P(X > Y) - P(X < Y) in [-1, 1]."""
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def eval_separation(real_scores: np.ndarray, neg_scores: np.ndarray) -> Dict[str, float]:
    y_true = np.concatenate([np.ones(len(real_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([real_scores, neg_scores])
    auroc = float(roc_auc_score(y_true, y_score))
    pval = float(ranksums(real_scores, neg_scores).pvalue)
    cd = cliffs_delta(real_scores, neg_scores)
    return {
        "auroc": round(auroc, 4),
        "cliffs_delta": round(cd, 4),
        "wilcoxon_p": pval,
        "real_mean": round(float(np.mean(real_scores)), 4),
        "neg_mean": round(float(np.mean(neg_scores)), 4),
    }


def build_evaluation_cohorts(df_test: pd.DataFrame, nodes: list[str], n_eval: int = 150, seed: int = 42):
    rng = np.random.default_rng(seed)
    res_cols = [c for c in nodes if c.startswith("Result.")]
    anom_cols = [c for c in nodes if c.startswith("Anomaly.")]
    res_idx = [nodes.index(c) for c in res_cols]
    anom_idx = [nodes.index(c) for c in anom_cols]

    # 1. Real test events with >= 1 operational Result
    has_res = df_test[res_cols].sum(axis=1) > 0
    df_real = df_test.loc[has_res].sample(n=min(n_eval, int(has_res.sum())), random_state=seed).reset_index(drop=True)
    X_real = df_real[nodes].to_numpy(dtype=np.float64)
    N, d = X_real.shape

    # 2. Random events preserving per-macro-group sparsity distribution of ASRS_test
    macro_to_idx = {}
    for i, c in enumerate(nodes):
        macro_to_idx.setdefault(get_macro_group(c), []).append(i)

    X_rand = np.zeros((N, d), dtype=np.float64)
    for i in range(N):
        # Sample number of active indicators in each macro-group from a random real row,
        # then pick random indicators uniformly within that macro-group (breaking causal coherence)
        for m, idxs in macro_to_idx.items():
            ref_row = X_real[rng.integers(0, N)]
            k = int(ref_row[idxs].sum())
            if m == "Result" and k == 0:
                k = 1
            if k > 0:
                chosen = rng.choice(idxs, size=min(k, len(idxs)), replace=False)
                X_rand[i, chosen] = 1.0

    # 3. Hard Negative 1 (Result-Swapped): keep all descriptors identical to real event,
    #    replace active Result.* with an equal number of randomly chosen INACTIVE Result.*
    X_res_swap = X_real.copy()
    for i in range(N):
        active_r = [j for j in res_idx if X_real[i, j] == 1]
        inactive_r = [j for j in res_idx if X_real[i, j] == 0]
        X_res_swap[i, res_idx] = 0.0
        chosen = rng.choice(inactive_r, size=min(len(active_r), len(inactive_r)), replace=False)
        X_res_swap[i, chosen] = 1.0

    # 4. Hard Negative 2 (Anomaly-Swapped): keep Tier 0, Tier 1, and Tier 3 identical,
    #    replace active Tier 2 Anomalies with unrelated inactive Anomalies (context-anomaly mismatch!)
    X_anom_swap = X_real.copy()
    for i in range(N):
        active_a = [j for j in anom_idx if X_real[i, j] == 1]
        inactive_a = [j for j in anom_idx if X_real[i, j] == 0]
        k_a = max(1, len(active_a))
        X_anom_swap[i, anom_idx] = 0.0
        chosen = rng.choice(inactive_a, size=min(k_a, len(inactive_a)), replace=False)
        X_anom_swap[i, chosen] = 1.0

    return {
        "Real_Test": X_real,
        "Random": X_rand,
        "HardNeg_ResultSwap": X_res_swap,
        "HardNeg_AnomalySwap": X_anom_swap,
    }


def verify_dowhy_gcm_equivalence(G: nx.DiGraph, df_train: pd.DataFrame, ensemble: BootstrapSCMEnsemble, X_sample: np.ndarray, nodes: list[str]):
    """Sanity check: verify FastBinarySCM matches DoWhy-GCM average_causal_effect on 8 real events."""
    df_tr_str = df_train[nodes].astype("string")
    cm = gcm.StructuralCausalModel(G.copy())
    for n in G.nodes():
        if G.in_degree(n) == 0:
            cm.set_causal_mechanism(n, gcm.EmpiricalDistribution())
        else:
            cm.set_causal_mechanism(n, gcm.ClassifierFCM(gcm.ml.create_logistic_regression_classifier()))
    gcm.fit(cm, df_tr_str)

    diffs = []
    res_nodes = [n for n in nodes if n.startswith("Result.")]
    for i in range(min(8, len(X_sample))):
        active_r = [r for r in res_nodes if X_sample[i, nodes.index(r)] == 1]
        if not active_r:
            continue
        target = active_r[0]
        parents = list(G.predecessors(target))
        if not parents:
            continue
        int_alt = {p: (lambda _, v=str(int(X_sample[i, nodes.index(p)])): v) for p in parents}
        int_ref = {p: (lambda _: "0") for p in parents}
        ace_raw = gcm.average_causal_effect(
            cm,
            target,
            interventions_alternative=int_alt,
            interventions_reference=int_ref,
            num_samples_to_draw=2000,
        )
        ace_gcm = float(np.asarray(ace_raw).ravel()[0])
        p_alt = float(ensemble.full_scm.predict_node_prob_direct(target, X_sample[i : i + 1])[0])
        p_ref = float(ensemble.full_scm.predict_node_prob_direct(target, np.zeros((1, len(nodes))))[0])
        ace_fast = p_alt - p_ref
        diffs.append(abs(ace_gcm - ace_fast))
    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    print(f"DoWhy-GCM vs FastBinarySCM mean |diff| over {len(diffs)} events: {mean_diff:.4f} (MC std ~0.01)")
    return mean_diff


def main():
    t0 = time.time()
    df_train, df_test, nodes = load_asrs_splits(
        train_path="../../data/datasets/ASRS_train.csv",
        test_path="../../data/datasets/ASRS_test.csv",
        include_primary_problem=False,
    )
    G = nx.read_gml(DAG_PATH)
    X_tr = df_train[nodes].to_numpy(dtype=np.float64)
    x_nom, nom_cols = build_nominal_event_vector(nodes, df_train)

    print(f"Loaded DAG ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges), train={X_tr.shape}")
    print(f"Nominal flight profile ({len(nom_cols)} active Tier-0 indicators): {nom_cols}")

    print("\nFitting 25-bootstrap FastBinarySCM ensemble on ASRS_train...")
    t_fit = time.time()
    ensemble = BootstrapSCMEnsemble(G, nodes, n_bootstrap=25, seed=SEED).fit(X_tr)
    print(f"  Ensemble fitted in {time.time() - t_fit:.2f}s.")

    cohorts = build_evaluation_cohorts(df_test, nodes, n_eval=N_EVAL, seed=SEED)

    # 1. Verify exact equivalence with DoWhy-GCM
    gcm_diff = verify_dowhy_gcm_equivalence(G, df_train, ensemble, cohorts["Real_Test"], nodes)

    # 2. Baseline diagnostics across all 26 Result.* nodes
    res_nodes = [n for n in nodes if n.startswith("Result.")]
    x_zero = np.zeros((1, len(nodes)), dtype=np.float64)
    x_nom_2d = x_nom.reshape(1, len(nodes))
    base_rows = []
    for r in res_nodes:
        p_marg = ensemble.full_scm.base_rates[r]
        p_zero = float(ensemble.full_scm.predict_node_prob_direct(r, x_zero)[0])
        p_nom = float(ensemble.full_scm.predict_node_prob_direct(r, x_nom_2d)[0])
        base_rows.append(
            {
                "result": r,
                "p_marginal_emp": round(p_marg, 4),
                "p_all_zero_do0": round(p_zero, 4),
                "p_nominal_flight": round(p_nom, 4),
                "n_parents": G.in_degree(r),
            }
        )
    df_base = pd.DataFrame(base_rows)
    df_base.to_csv(os.path.join(OUT_DIR, "baseline_diagnostics.csv"), index=False)
    print("\n=== BASELINE PROBABILITIES SUMMARY (across 26 Results) ===")
    print(
        f"  Mean P(Y=1) marginal: {df_base['p_marginal_emp'].mean():.4f} | "
        f"all_zero do(0): {df_base['p_all_zero_do0'].mean():.4f} (max={df_base['p_all_zero_do0'].max():.4f}) | "
        f"nominal flight: {df_base['p_nominal_flight'].mean():.4f} (max={df_base['p_nominal_flight'].max():.4f})"
    )

    # 3. 3 Baselines x 3 Scopes (+ normalized marginal) ablation matrix
    print("\n================ 3 BASELINES x 3 INTERVENTION SCOPES ABLATION ================")
    ablation_rows = []
    configs = []
    for scope in ["direct_all_ancestors", "root_propagated", "tiered_chain", "tiered_chain_geom"]:
        for baseline, norm in [
            ("all_zero", False),
            ("marginal", False),
            ("marginal", True),
            ("nominal", False),
        ]:
            configs.append((scope, baseline, norm))

    for scope, baseline, norm in configs:
        label = f"{scope} | {baseline}{'_norm' if norm else ''}"
        c_scores = {}
        c_diags = {}
        for cname, X_c in cohorts.items():
            sc, dg = ensemble.score_events(
                X_c,
                baseline=baseline,
                scope=scope,
                x_nominal=x_nom,
                normalize=norm,
                confidence_level=0.95,
                max_ci_width=None,
                n_mc=150,
            )
            c_scores[cname] = sc
            c_diags[cname] = dg

        sep_rand = eval_separation(c_scores["Real_Test"], c_scores["Random"])
        sep_rswap = eval_separation(c_scores["Real_Test"], c_scores["HardNeg_ResultSwap"])
        sep_aswap = eval_separation(c_scores["Real_Test"], c_scores["HardNeg_AnomalySwap"])

        row = {
            "scope": scope,
            "baseline": f"{baseline}{'_norm' if norm else ''}",
            "real_mean": sep_rand["real_mean"],
            "rand_mean": sep_rand["neg_mean"],
            "rswap_mean": sep_rswap["neg_mean"],
            "aswap_mean": sep_aswap["neg_mean"],
            "auroc_vs_random": sep_rand["auroc"],
            "cliffs_vs_random": sep_rand["cliffs_delta"],
            "p_vs_random": sep_rand["wilcoxon_p"],
            "auroc_vs_result_swap": sep_rswap["auroc"],
            "cliffs_vs_result_swap": sep_rswap["cliffs_delta"],
            "p_vs_result_swap": sep_rswap["wilcoxon_p"],
            "auroc_vs_anomaly_swap": sep_aswap["auroc"],
            "cliffs_vs_anomaly_swap": sep_aswap["cliffs_delta"],
            "p_vs_anomaly_swap": sep_aswap["wilcoxon_p"],
            "real_pct_zeroed_lb": c_diags["Real_Test"]["pct_zeroed_lb"],
            "rand_pct_zeroed_lb": c_diags["Random"]["pct_zeroed_lb"],
            "real_ci_width_med": c_diags["Real_Test"]["ci_width_median"],
            "rand_ci_width_med": c_diags["Random"]["ci_width_median"],
        }
        ablation_rows.append(row)
        print(
            f"  {label:<38} | AUROC(Rand)={sep_rand['auroc']:.4f} | "
            f"AUROC(ResSwap)={sep_rswap['auroc']:.4f} | AUROC(AnomSwap)={sep_aswap['auroc']:.4f} | "
            f"zeroLB(R/N)={c_diags['Real_Test']['pct_zeroed_lb']:4.1f}%/{c_diags['Random']['pct_zeroed_lb']:4.1f}%"
        )

    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(os.path.join(OUT_DIR, "point3_ablation_matrix.csv"), index=False)

    # 4. CI Sensitivity Analysis (R3.4) on recommended configuration (tiered_chain_geom + nominal)
    print("\n================ CI SENSITIVITY ANALYSIS (R3.4) ================")
    ci_rows = []
    for cl in [0.90, 0.95, 0.99]:
        for mw in [0.05, 0.10, 0.20, 0.30, None]:
            sc_real, dg_real = ensemble.score_events(
                cohorts["Real_Test"],
                baseline="nominal",
                scope="tiered_chain_geom",
                x_nominal=x_nom,
                normalize=False,
                confidence_level=cl,
                max_ci_width=mw,
            )
            sc_rand, dg_rand = ensemble.score_events(
                cohorts["Random"],
                baseline="nominal",
                scope="tiered_chain_geom",
                x_nominal=x_nom,
                normalize=False,
                confidence_level=cl,
                max_ci_width=mw,
            )
            sc_rswap, _ = ensemble.score_events(
                cohorts["HardNeg_ResultSwap"],
                baseline="nominal",
                scope="tiered_chain_geom",
                x_nominal=x_nom,
                normalize=False,
                confidence_level=cl,
                max_ci_width=mw,
            )
            sc_aswap, _ = ensemble.score_events(
                cohorts["HardNeg_AnomalySwap"],
                baseline="nominal",
                scope="tiered_chain_geom",
                x_nominal=x_nom,
                normalize=False,
                confidence_level=cl,
                max_ci_width=mw,
            )
            s_rand = eval_separation(sc_real, sc_rand)
            s_rs = eval_separation(sc_real, sc_rswap)
            s_as = eval_separation(sc_real, sc_aswap)
            ci_rows.append(
                {
                    "confidence_level": cl,
                    "max_ci_width": "inf" if mw is None else mw,
                    "auroc_vs_random": s_rand["auroc"],
                    "auroc_vs_result_swap": s_rs["auroc"],
                    "auroc_vs_anomaly_swap": s_as["auroc"],
                    "real_mean": s_rand["real_mean"],
                    "real_pct_zeroed_lb": dg_real["pct_zeroed_lb"],
                    "real_pct_zeroed_width": dg_real["pct_zeroed_width"],
                    "rand_pct_zeroed_lb": dg_rand["pct_zeroed_lb"],
                    "rand_pct_zeroed_width": dg_rand["pct_zeroed_width"],
                    "real_ci_width_med": dg_real["ci_width_median"],
                    "real_ci_width_p90": dg_real["ci_width_p90"],
                    "real_ci_width_max": dg_real["ci_width_max"],
                }
            )
            print(
                f"  CL={cl:.2f}, maxW={'inf':>4} -> "
                if mw is None
                else f"  CL={cl:.2f}, maxW={mw:4.2f} -> ",
                end="",
            )
            print(
                f"AUROC(Rand/Res/Anom)={s_rand['auroc']:.3f}/{s_rs['auroc']:.3f}/{s_as['auroc']:.3f} | "
                f"zeroLB={dg_real['pct_zeroed_lb']:4.1f}% | zeroW={dg_real['pct_zeroed_width']:4.1f}% | "
                f"medW={dg_real['ci_width_median']:.3f}"
            )
    df_ci = pd.DataFrame(ci_rows)
    df_ci.to_csv(os.path.join(OUT_DIR, "point3_ci_sensitivity.csv"), index=False)

    # 5. Summary plot of AUROC across baselines & scopes
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    metrics = [
        ("auroc_vs_random", "Real vs Random"),
        ("auroc_vs_result_swap", "Real vs HardNeg (Result Swap)"),
        ("auroc_vs_anomaly_swap", "Real vs HardNeg (Anomaly Swap)"),
    ]
    baselines_order = ["all_zero", "marginal", "marginal_norm", "nominal"]
    scopes_order = ["direct_all_ancestors", "root_propagated", "tiered_chain", "tiered_chain_geom"]
    x = np.arange(len(baselines_order))
    width = 0.20

    for ax, (col, title) in zip(axes, metrics):
        for idx, sc in enumerate(scopes_order):
            vals = [
                df_abl[(df_abl["scope"] == sc) & (df_abl["baseline"] == b)][col].values[0]
                for b in baselines_order
            ]
            ax.bar(x + (idx - 1.5) * width, vals, width=width, label=sc)
        ax.set_xticks(x)
        ax.set_xticklabels(baselines_order, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0.45, 1.0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("AUROC (ASRS_test, N=150)")
    axes[2].legend(title="Intervention Scope", loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "point3_ablation_plot.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "point3_ablation_plot.png"), dpi=160)
    plt.close()

    meta = {
        "dag_path": DAG_PATH,
        "n_eval_per_cohort": N_EVAL,
        "n_bootstrap_models": 25,
        "dowhy_gcm_mean_abs_diff": round(gcm_diff, 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(OUT_DIR, "point3_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nPoint 3 experiments completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
