"""
Point 2 — DAGMA-Linear Diagnostics Suite (addresses AE, R1.2, R1.4, R1.5, R2.5, R3.3):
  - Exp 2A: DAGMA threshold sweep (tau in {0.0001, 0.01, 0.05, 0.1, 0.2, 0.3})
  - Exp 2B: Domain-constraint ablation (unconstrained, minimal_old, tiered_no_pp, tiered_with_pp)
  - Exp 2C: Bootstrap structural stability (20 resamples on ASRS_train)
  - Export: Readable causal subgraph around a key Result node (PDF + PNG + DOT + JSON)
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from algorithms import run_dagma_linear
from causal_tiers import (
    compare_dags,
    compute_structural_stats,
    enforce_tiers_and_dag,
    evaluate_dowhy_gcm,
    evaluate_out_of_sample_mechanisms,
    get_tier,
    load_asrs_splits,
)

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs/dagma_diagnostics"
os.makedirs(OUT_DIR, exist_ok=True)

THRESHOLDS = [0.0001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
N_BOOTSTRAP = 20
BOOTSTRAP_JOBS = 1  # GPU-accelerated DAGMA runs sequentially (~5-10s/rep) without VRAM contention


def run_exp_2a_threshold_sweep(df_train: pd.DataFrame, df_test: pd.DataFrame, nodes: list[str]):
    print("\n================ EXP 2A: DAGMA THRESHOLD SWEEP ================")
    X_tr = df_train.to_numpy(dtype=np.float64)
    w_cache = os.path.join(OUT_DIR, "W_dagma_tiered_no_pp.npy")
    if os.path.exists(w_cache):
        W_raw = np.load(w_cache)
        print(f"  Loaded cached W_raw from {w_cache}")
    else:
        _, W_raw, _ = run_dagma_linear(X_tr, nodes, mode="tiered", w_threshold=0.0, lambda1=0.03)
        np.save(w_cache, W_raw)

    rows = []
    graphs = {}
    for tau in THRESHOLDS:
        G, proj = enforce_tiers_and_dag(W_raw, nodes, mode="tiered", threshold=tau)
        graphs[tau] = G
        struct = compute_structural_stats(G)
        oos = evaluate_out_of_sample_mechanisms(G, df_train, df_test)
        # Run fast DoWhy-GCM (KL + CRPS) on every threshold; full falsification runs on selected tau in Exp 2B
        gcm_ev = evaluate_dowhy_gcm(G, df_train, df_test, evaluate_structure=False, max_num_samples=800)
        row = {
            "tau": tau,
            **struct,
            **oos,
            "gcm_kl_divergence": gcm_ev.get("gcm_kl_divergence"),
            "gcm_mean_crps_results": gcm_ev.get("gcm_mean_crps_results"),
            "removed_by_cycles": proj["removed_by_cycles"],
        }
        rows.append(row)
        print(
            f"  tau={tau:<6} | edges={struct['n_edges']:4d} | max_in={struct['max_in_deg']:2d} | "
            f"res_reach={struct['n_results_reachable']:2d}/26 | "
            f"test_AUROC={oos['test_mean_auroc_results']:.4f} | "
            f"test_Brier={oos['test_mean_brier_results']:.5f} | "
            f"test_LL_all={oos['test_mean_ll_all_nodes']:.5f} | "
            f"BIC={oos['bic_proxy']:.1f} | "
            f"KL={gcm_ev.get('gcm_kl_divergence')}"
        )

    df_sweep = pd.DataFrame(rows)
    df_sweep.to_csv(os.path.join(OUT_DIR, "exp2a_threshold_sweep.csv"), index=False)

    # Select optimal tau by held-out BIC proxy (balancing test fit & parsimony) among graphs with >=20 reachable results
    valid_df = df_sweep[df_sweep["n_results_reachable"] >= 20]
    if valid_df.empty:
        valid_df = df_sweep
    best_tau = float(valid_df.sort_values("bic_proxy", ascending=False).iloc[0]["tau"])
    print(f"  --> Principled selected tau (best held-out BIC proxy): {best_tau}")

    # Plot threshold sweep tradeoff
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    x_labels = [str(t) for t in df_sweep["tau"]]
    x_pos = np.arange(len(x_labels))

    axes[0].plot(x_pos, df_sweep["n_edges"], marker="o", color="#1f77b4")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(x_labels, rotation=30)
    axes[0].set_xlabel("DAGMA Threshold (τ)")
    axes[0].set_ylabel("Number of Edges")
    axes[0].set_title("Graph Sparsity vs τ")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_pos, df_sweep["test_mean_auroc_results"], marker="s", color="#2ca02c", label="Mean AUROC (Results)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(x_labels, rotation=30)
    axes[1].set_xlabel("DAGMA Threshold (τ)")
    axes[1].set_ylabel("Held-out AUROC (ASRS_test)")
    axes[1].set_title("Result Prediction vs τ")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x_pos, df_sweep["test_mean_ll_all_nodes"], marker="^", color="#d62728")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(x_labels, rotation=30)
    axes[2].set_xlabel("DAGMA Threshold (τ)")
    axes[2].set_ylabel("Mean Held-out Log-Lik (All Nodes)")
    axes[2].set_title("Held-out Likelihood vs τ")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "exp2a_threshold_sweep.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "exp2a_threshold_sweep.png"), dpi=160)
    plt.close()

    return best_tau, W_raw, graphs[best_tau], df_sweep


def run_exp_2b_constraint_ablation(best_tau: float):
    print(f"\n================ EXP 2B: CONSTRAINT ABLATION (tau={best_tau}) ================")
    df_tr_nopp, df_te_nopp, nodes_nopp = load_asrs_splits(include_primary_problem=False)
    df_tr_pp, df_te_pp, nodes_pp = load_asrs_splits(include_primary_problem=True)

    configs = [
        ("unconstrained_no_pp", df_tr_nopp, df_te_nopp, nodes_nopp, "unconstrained"),
        ("minimal_old_no_pp", df_tr_nopp, df_te_nopp, nodes_nopp, "minimal_old"),
        ("tiered_no_pp", df_tr_nopp, df_te_nopp, nodes_nopp, "tiered"),
        ("tiered_with_pp", df_tr_pp, df_te_pp, nodes_pp, "tiered"),
    ]

    ablation_rows = []
    graphs = {}
    for name, df_tr, df_te, nodes, mode in configs:
        G, W_raw, meta = run_dagma_linear(
            df_tr.to_numpy(dtype=np.float64), nodes, mode=mode, w_threshold=best_tau, lambda1=0.03
        )
        graphs[name] = G
        nx.write_gml(G, os.path.join(OUT_DIR, f"dag_{name}.gml"))
        struct = compute_structural_stats(G)
        oos = evaluate_out_of_sample_mechanisms(G, df_tr, df_te)
        gcm_ev = evaluate_dowhy_gcm(G, df_tr, df_te, evaluate_structure=True, max_num_samples=800)

        row = {
            "config": name,
            "mode": mode,
            "elapsed_sec": meta["elapsed_sec"],
            "forbidden_pairs_spec": meta["excluded_spec"]["total_forbidden"],
            **struct,
            **oos,
            "gcm_kl_divergence": gcm_ev.get("gcm_kl_divergence"),
            "gcm_mean_crps_results": gcm_ev.get("gcm_mean_crps_results"),
            "gcm_lmc_violation_pct": gcm_ev.get("gcm_lmc_violation_pct"),
            "gcm_falsification_pvalue": gcm_ev.get("gcm_falsification_pvalue"),
            "gcm_falsified": gcm_ev.get("gcm_falsified"),
        }
        ablation_rows.append(row)
        print(
            f"  {name:<20} | nodes={struct['n_nodes']:3d} | edges={struct['n_edges']:4d} | "
            f"tier_viol={struct['n_tier_violations']:3d} | res_out={struct['n_result_outgoing_edges']:2d} | "
            f"AUROC={oos['test_mean_auroc_results']:.4f} | Brier={oos['test_mean_brier_results']:.5f} | "
            f"KL={gcm_ev.get('gcm_kl_divergence')}"
        )

    # Compute exact edge diffs relative to unconstrained_no_pp (for R1.5 & R3.3)
    diff_rows = []
    G_ref = graphs["unconstrained_no_pp"]
    for name in ["minimal_old_no_pp", "tiered_no_pp"]:
        diff = compare_dags(G_ref, graphs[name])
        diff_rows.append({"reference": "unconstrained_no_pp", "target": name, **diff})
        print(
            f"  Diff vs unconstrained -> {name}: common={diff['common_edges']}, "
            f"added={diff['added_edges']}, removed={diff['removed_edges']}, "
            f"reversed={diff['reversed_edges']}, SHD={diff['shd']}, F1={diff['edge_f1']}"
        )

    # Also compare tiered_no_pp vs tiered_with_pp on the shared 165-node subgraph
    G_pp_sub = graphs["tiered_with_pp"].subgraph(nodes_nopp).copy()
    diff_pp = compare_dags(graphs["tiered_no_pp"], G_pp_sub)
    diff_rows.append({"reference": "tiered_no_pp", "target": "tiered_with_pp (shared 165 nodes)", **diff_pp})
    print(
        f"  Diff tiered_no_pp vs tiered_with_pp (shared 165): common={diff_pp['common_edges']}, "
        f"added={diff_pp['added_edges']}, removed={diff_pp['removed_edges']}, SHD={diff_pp['shd']}, F1={diff_pp['edge_f1']}"
    )

    pd.DataFrame(ablation_rows).to_csv(os.path.join(OUT_DIR, "exp2b_constraint_ablation.csv"), index=False)
    pd.DataFrame(diff_rows).to_csv(os.path.join(OUT_DIR, "exp2b_constraint_edge_diffs.csv"), index=False)
    return graphs


def _single_bootstrap(seed: int, X_tr: np.ndarray, nodes: list[str], best_tau: float):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X_tr), size=len(X_tr))
    X_boot = X_tr[idx]
    G_b, _, _ = run_dagma_linear(X_boot, nodes, mode="tiered", w_threshold=best_tau, lambda1=0.03)
    return list(G_b.edges())


def run_exp_2c_bootstrap(
    df_train: pd.DataFrame, nodes: list[str], G_full: nx.DiGraph, best_tau: float
):
    print(f"\n================ EXP 2C: BOOTSTRAP STABILITY (B={N_BOOTSTRAP}, tau={best_tau}) ================")
    t0 = time.time()
    X_tr = df_train.to_numpy(dtype=np.float64)
    seeds = [100 + b for b in range(N_BOOTSTRAP)]

    boot_edge_lists = Parallel(n_jobs=BOOTSTRAP_JOBS)(
        delayed(_single_bootstrap)(s, X_tr, nodes, best_tau) for s in seeds
    )
    elapsed = round(time.time() - t0, 2)

    edge_counter = Counter()
    boot_graphs = []
    vs_full_shd, vs_full_f1, vs_full_skel = [], [], []
    for edges in boot_edge_lists:
        G_b = nx.DiGraph()
        G_b.add_nodes_from(nodes)
        G_b.add_edges_from(edges)
        boot_graphs.append(G_b)
        for e in edges:
            edge_counter[e] += 1
        d = compare_dags(G_full, G_b)
        vs_full_shd.append(d["shd"])
        vs_full_f1.append(d["edge_f1"])
        vs_full_skel.append(d["skeleton_f1"])

    # Pairwise SHD & F1 among bootstrap replicates
    pair_shd, pair_f1 = [], []
    for i in range(len(boot_graphs)):
        for j in range(i + 1, len(boot_graphs)):
            d = compare_dags(boot_graphs[i], boot_graphs[j])
            pair_shd.append(d["shd"])
            pair_f1.append(d["edge_f1"])

    # Edge inclusion frequencies
    full_edges = set(G_full.edges())
    freq_rows = []
    for (u, v), cnt in edge_counter.most_common():
        freq_rows.append(
            {
                "source": u,
                "target": v,
                "source_tier": get_tier(u),
                "target_tier": get_tier(v),
                "boot_count": cnt,
                "boot_freq": round(cnt / N_BOOTSTRAP, 3),
                "in_full_dag": (u, v) in full_edges,
                "full_weight": round(float(G_full[u][v]["weight"]), 4) if (u, v) in full_edges else 0.0,
            }
        )
    df_freq = pd.DataFrame(freq_rows)
    df_freq.to_csv(os.path.join(OUT_DIR, "exp2c_bootstrap_edge_frequencies.csv"), index=False)

    full_edge_freqs = [edge_counter.get(e, 0) / N_BOOTSTRAP for e in full_edges]
    summary = {
        "n_bootstrap": N_BOOTSTRAP,
        "tau": best_tau,
        "elapsed_sec": elapsed,
        "full_dag_edges": len(full_edges),
        "mean_boot_edges": round(float(np.mean([G_b.number_of_edges() for G_b in boot_graphs])), 2),
        "std_boot_edges": round(float(np.std([G_b.number_of_edges() for G_b in boot_graphs])), 2),
        "vs_full_shd_mean": round(float(np.mean(vs_full_shd)), 2),
        "vs_full_shd_std": round(float(np.std(vs_full_shd)), 2),
        "vs_full_edge_f1_mean": round(float(np.mean(vs_full_f1)), 4),
        "vs_full_edge_f1_std": round(float(np.std(vs_full_f1)), 4),
        "pairwise_shd_mean": round(float(np.mean(pair_shd)), 2),
        "pairwise_edge_f1_mean": round(float(np.mean(pair_f1)), 4),
        "full_edges_freq_ge_50pct": int(sum(1 for f in full_edge_freqs if f >= 0.5)),
        "full_edges_freq_ge_80pct": int(sum(1 for f in full_edge_freqs if f >= 0.8)),
        "pct_full_edges_ge_50pct": round(100.0 * sum(1 for f in full_edge_freqs if f >= 0.5) / max(1, len(full_edges)), 1),
        "pct_full_edges_ge_80pct": round(100.0 * sum(1 for f in full_edge_freqs if f >= 0.8) / max(1, len(full_edges)), 1),
        "mean_freq_of_full_edges": round(float(np.mean(full_edge_freqs)), 4) if full_edge_freqs else 0.0,
    }
    with open(os.path.join(OUT_DIR, "exp2c_bootstrap_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("  Bootstrap summary:", json.dumps(summary, indent=2))
    return edge_counter, summary


def export_readable_subgraph(
    G_full: nx.DiGraph,
    edge_counter: Counter,
    target_node: str = "Result.Flight Crew.Landed In Emergency Condition",
    top_k_parents: int = 8,
    top_k_grandparents_per_parent: int = 2,
):
    """Export a clean, interpretable causal subgraph around a key Result node (for R2)."""
    if target_node not in G_full:
        result_nodes = [n for n in G_full.nodes() if n.startswith("Result.")]
        target_node = max(result_nodes, key=lambda r: G_full.in_degree(r))

    # Select top direct parents of target_node by |weight|
    parents = sorted(
        G_full.predecessors(target_node),
        key=lambda u: abs(G_full[u][target_node].get("weight", 0.0)),
        reverse=True,
    )[:top_k_parents]

    selected_nodes = {target_node} | set(parents)
    for p in parents:
        gps = sorted(
            G_full.predecessors(p),
            key=lambda u: abs(G_full[u][p].get("weight", 0.0)),
            reverse=True,
        )[:top_k_grandparents_per_parent]
        selected_nodes.update(gps)

    sub = nx.DiGraph()
    for n in selected_nodes:
        sub.add_node(n, tier=int(get_tier(n)))
    for u, v in G_full.subgraph(selected_nodes).edges():
        sub.add_edge(
            u,
            v,
            weight=float(G_full[u][v].get("weight", 0.0)),
            boot_freq=round(edge_counter.get((u, v), 0) / N_BOOTSTRAP, 2),
        )

    nx.write_gml(sub, os.path.join(OUT_DIR, "subgraph_emergency_landing.gml"))

    # Save structured edge table for transparency
    sub_edges = [
        {
            "source": u,
            "target": v,
            "source_tier": get_tier(u),
            "target_tier": get_tier(v),
            "weight": round(float(sub[u][v]["weight"]), 3),
            "boot_freq": sub[u][v]["boot_freq"],
        }
        for u, v in sorted(sub.edges(), key=lambda e: -abs(sub[e[0]][e[1]]["weight"]))
    ]
    with open(os.path.join(OUT_DIR, "subgraph_emergency_landing.json"), "w") as f:
        json.dump({"target": target_node, "n_nodes": sub.number_of_nodes(), "edges": sub_edges}, f, indent=2)

    # Layered Tier Visualization (Tier 0 -> Tier 1 -> Tier 2 -> Tier 3)
    tier_colors = {0: "#d9edf7", 1: "#fcf8e3", 2: "#f2dede", 3: "#e8d5f5"}
    tier_borders = {0: "#31708f", 1: "#8a6d3b", 2: "#a94442", 3: "#5b2c6f"}

    by_tier = {0: [], 1: [], 2: [], 3: []}
    for n in sub.nodes():
        by_tier[get_tier(n)].append(n)

    pos = {}
    for t in range(4):
        tier_nodes = sorted(by_tier[t])
        k = len(tier_nodes)
        for idx, n in enumerate(tier_nodes):
            x = (idx - (k - 1) / 2.0) * 2.4
            y = -t * 2.2
            pos[n] = (x, y)

    fig, ax = plt.subplots(figsize=(14, 8))
    for t in range(4):
        tn = by_tier[t]
        if not tn:
            continue
        nx.draw_networkx_nodes(
            sub,
            pos,
            nodelist=tn,
            node_color=tier_colors[t],
            edgecolors=tier_borders[t],
            node_size=2600,
            linewidths=1.8,
            ax=ax,
        )

    pos_edges = [(u, v) for u, v in sub.edges() if sub[u][v]["weight"] >= 0]
    neg_edges = [(u, v) for u, v in sub.edges() if sub[u][v]["weight"] < 0]
    nx.draw_networkx_edges(sub, pos, edgelist=pos_edges, edge_color="#2c3e50", arrows=True, arrowsize=14, width=1.6, ax=ax, connectionstyle="arc3,rad=0.06")
    nx.draw_networkx_edges(sub, pos, edgelist=neg_edges, edge_color="#c0392b", style="dashed", arrows=True, arrowsize=14, width=1.4, ax=ax, connectionstyle="arc3,rad=0.06")

    def _short(name: str) -> str:
        parts = name.split(".")
        if len(parts) >= 3:
            return f"{parts[0][:4]}.\n{parts[-1]}"
        return f"{parts[0][:6]}.\n{parts[-1]}"

    labels = {n: _short(n) for n in sub.nodes()}
    nx.draw_networkx_labels(sub, pos, labels=labels, font_size=7.5, font_weight="bold", ax=ax)
    edge_labels = {
        (u, v): f"{sub[u][v]['weight']:+.2f}\n({int(sub[u][v]['boot_freq']*100)}%)"
        for u, v in sub.edges()
    }
    nx.draw_networkx_edge_labels(sub, pos, edge_labels=edge_labels, font_size=6.5, ax=ax)

    ax.set_title(f"Learned Tiered Causal Subgraph around '{target_node}'\n(edge label: DAGMA weight & bootstrap stability %)", fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "subgraph_emergency_landing.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "subgraph_emergency_landing.png"), dpi=160)
    plt.close()
    print(f"\nExported readable subgraph ({sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges) to {OUT_DIR}")


def main():
    t_all = time.time()
    df_train, df_test, nodes = load_asrs_splits(include_primary_problem=False)
    print(f"Loaded ASRS (no Primary Problem): train={df_train.shape}, test={df_test.shape}")

    best_tau, W_raw, G_best, _ = run_exp_2a_threshold_sweep(df_train, df_test, nodes)
    run_exp_2b_constraint_ablation(best_tau)
    edge_counter, _ = run_exp_2c_bootstrap(df_train, nodes, G_best, best_tau)
    export_readable_subgraph(G_best, edge_counter)

    print(f"\nAll DAGMA diagnostics completed in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
