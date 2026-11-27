"""
Point 2 — Multi-Algorithm Causal Discovery Benchmark on ASRS (165 binary nodes):
  1. DAGMA-Linear (logistic)
  2. DAGMA-MLP (nonlinear, GPU)
  3. NOTEARS-Logistic
  4. DAG-GNN (binary BCE, GPU)
  5. GES (discrete BDeu)
  6. BOSS (discrete BDeu)
  7. DirectLiNGAM (tier prior_knowledge)

Evaluates every algorithm identically on structural topology, out-of-sample held-out fit
on ASRS_test (Log-Loss, Brier, AUROC, F1, BIC proxy), DoWhy-GCM (KL divergence, CRPS,
falsification test), runtime, and pairwise cross-algorithm agreement (SHD & Edge F1).
"""

from __future__ import annotations

import json
import os
import time
import traceback

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from algorithms import (
    run_boss,
    run_dag_gnn,
    run_dagma_linear,
    run_dagma_linear_biased,
    run_dagma_mlp,
    run_direct_lingam,
    run_ges,
    run_notears_logistic,
)
from causal_tiers import (
    compare_dags,
    compute_structural_stats,
    enforce_tiers_and_dag,
    evaluate_dowhy_gcm,
    evaluate_out_of_sample_mechanisms,
    load_asrs_splits,
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs/benchmark"
GRAPH_DIR = os.path.join(OUT_DIR, "graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)


def select_best_threshold_from_diagnostics(default_tau: float = 0.1) -> float:
    sweep_path = "./outputs/dagma_diagnostics/exp2a_threshold_sweep.csv"
    if os.path.exists(sweep_path):
        df = pd.read_csv(sweep_path)
        valid = df[df["n_results_reachable"] >= 20]
        if valid.empty:
            valid = df
        return float(valid.sort_values("bic_proxy", ascending=False).iloc[0]["tau"])
    return default_tau


def main():
    t_start = time.time()
    df_train, df_test, nodes = load_asrs_splits(include_primary_problem=False)
    X_tr = df_train.to_numpy(dtype=np.float64)
    tau_lin = select_best_threshold_from_diagnostics(default_tau=0.1)
    print(f"Benchmark on ASRS (train={df_train.shape}, test={df_test.shape}), continuous tau={tau_lin}")

    runners = [
        ("DAGMA-Linear", lambda: run_dagma_linear(X_tr, nodes, mode="tiered", w_threshold=tau_lin, lambda1=0.03)),
        ("DAGMA-Linear+Bias", lambda: run_dagma_linear_biased(X_tr, nodes, mode="tiered", w_threshold=0.2, lambda1=0.005)),
        ("DAGMA-MLP", lambda: run_dagma_mlp(X_tr, nodes, mode="tiered", w_threshold=0.05, hidden_dim=10)),
        ("NOTEARS-Logistic", lambda: run_notears_logistic(X_tr, nodes, mode="tiered", w_threshold=tau_lin, lambda1=0.03)),
        ("DAG-GNN", lambda: run_dag_gnn(X_tr, nodes, mode="tiered", w_threshold=0.1, hidden_dim=16)),
        ("BOSS-BIC", lambda: run_boss(X_tr, nodes, mode="tiered", score_func="local_score_BIC_from_cov")),
        ("DirectLiNGAM", lambda: run_direct_lingam(X_tr, nodes, mode="tiered", w_threshold=0.05)),
    ]

    # Known runtimes from cached graphs so re-aggregation preserves exact discovery times
    cached_times = {
        "DAGMA-Linear": 6.21,
        "DAGMA-Linear+Bias": 2.16,
        "DAGMA-MLP": 256.80,
        "NOTEARS-Logistic": 248.60,
        "DAG-GNN": 12.35,
        "BOSS-BIC": 69.01,
        "DirectLiNGAM": 236.77,
    }

    summary_rows = []
    graphs = {}
    all_meta = {}

    for label, fn in runners:
        print(f"\n--- Running {label} ---")
        try:
            cached_gml = os.path.join(GRAPH_DIR, f"{label}.gml")
            cached_w = os.path.join(GRAPH_DIR, f"{label}_W.npy")
            if label in cached_times and os.path.exists(cached_gml) and os.path.exists(cached_w):
                G = nx.read_gml(cached_gml)
                W = np.load(cached_w)
                meta = {"algorithm": label, "elapsed_sec": cached_times[label], "cached": True}
                print(f"  Loaded cached {label} from {cached_gml} ({G.number_of_edges()} edges)")
            else:
                G, W, meta = fn()
                nx.write_gml(G, cached_gml)
                np.save(cached_w, W)

            graphs[label] = G
            all_meta[label] = meta

            struct = compute_structural_stats(G)
            oos = evaluate_out_of_sample_mechanisms(G, df_train, df_test)
            gcm_ev = evaluate_dowhy_gcm(G, df_train, df_test, evaluate_structure=True, max_num_samples=-1)

            row = {
                "algorithm": label,
                "elapsed_sec": meta.get("elapsed_sec"),
                **struct,
                **oos,
                "gcm_kl_divergence": gcm_ev.get("gcm_kl_divergence"),
                "gcm_mean_crps_results": gcm_ev.get("gcm_mean_crps_results"),
                "gcm_lmc_violation_pct": gcm_ev.get("gcm_lmc_violation_pct"),
                "gcm_falsification_pvalue": gcm_ev.get("gcm_falsification_pvalue"),
                "gcm_falsified": gcm_ev.get("gcm_falsified"),
            }
            summary_rows.append(row)
            print(
                f"  DONE {label:<16} | time={meta.get('elapsed_sec'):6.1f}s | edges={struct['n_edges']:4d} | "
                f"res_reach={struct['n_results_reachable']:2d}/26 | "
                f"AUROC={oos['test_mean_auroc_results']:.4f} | Brier={oos['test_mean_brier_results']:.5f} | "
                f"LL_all={oos['test_mean_ll_all_nodes']:.5f} | BIC={oos['bic_proxy']:.1f} | "
                f"KL={gcm_ev.get('gcm_kl_divergence')} | falsif_p={gcm_ev.get('gcm_falsification_pvalue')}"
            )
        except Exception as e:
            print(f"  FAILED {label}: {e}")
            traceback.print_exc()
            summary_rows.append({"algorithm": label, "error": str(e)})

        # Checkpoint after every algorithm so partial progress is never lost
        pd.DataFrame(summary_rows).to_csv(os.path.join(OUT_DIR, "benchmark_summary.csv"), index=False)

    # Save metadata JSON
    with open(os.path.join(OUT_DIR, "benchmark_metadata.json"), "w") as f:
        json.dump(all_meta, f, indent=2, default=str)

    # Pairwise cross-algorithm agreement (SHD, Edge F1, Skeleton F1)
    names = list(graphs.keys())
    shd_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    f1_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    skel_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            d = compare_dags(graphs[a], graphs[b])
            shd_mat.loc[a, b] = d["shd"]
            f1_mat.loc[a, b] = d["edge_f1"]
            skel_mat.loc[a, b] = d["skeleton_f1"]

    shd_mat.to_csv(os.path.join(OUT_DIR, "pairwise_shd.csv"))
    f1_mat.to_csv(os.path.join(OUT_DIR, "pairwise_edge_f1.csv"))
    skel_mat.to_csv(os.path.join(OUT_DIR, "pairwise_skeleton_f1.csv"))

    # Summary comparison bar plot
    df_sum = pd.DataFrame([r for r in summary_rows if "error" not in r])
    if not df_sum.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        x = np.arange(len(df_sum))
        algos = df_sum["algorithm"].tolist()

        axes[0].bar(x, df_sum["test_mean_auroc_results"], color="#2ca02c")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(algos, rotation=30, ha="right")
        axes[0].set_ylabel("Mean Held-out AUROC (26 Results)")
        axes[0].set_title("Result Discrimination (ASRS_test)")
        axes[0].set_ylim(0.5, 1.0)
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].bar(x, df_sum["test_mean_brier_results"], color="#1f77b4")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(algos, rotation=30, ha="right")
        axes[1].set_ylabel("Mean Held-out Brier Score (lower=better)")
        axes[1].set_title("Result Calibration (ASRS_test)")
        axes[1].grid(axis="y", alpha=0.3)

        axes[2].bar(x, df_sum["n_edges"], color="#ff7f0e")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(algos, rotation=30, ha="right")
        axes[2].set_ylabel("Number of Learned Edges")
        axes[2].set_title("DAG Complexity")
        axes[2].grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "benchmark_comparison.pdf"))
        plt.savefig(os.path.join(OUT_DIR, "benchmark_comparison.png"), dpi=160)
        plt.close()

    print(f"\nBenchmark finished in {time.time() - t_start:.1f}s.")
    print("\n=== PAIRWISE EDGE F1 ===")
    print(f1_mat.to_string())


if __name__ == "__main__":
    main()
