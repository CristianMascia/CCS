"""
Causal Tiers, domain constraint builders, DAG projection utilities, and
unified out-of-sample / DoWhy-GCM evaluation metrics for ASRS causal discovery.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Dict, List, Optional, Tuple

import dowhy.gcm as gcm
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, log_loss, roc_auc_score

# Compatibility shim: networkx >=3.5 removed nx.d_separated (renamed to nx.is_d_separator)
# which dowhy 0.12 still invokes inside gcm.falsify.
if not hasattr(nx, "d_separated"):
    nx.d_separated = nx.is_d_separator

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 4-Tier Causal Stratification grounded in ASRS schema & operational timeline
# ---------------------------------------------------------------------------
# Tier 0: Pre-existing operational, environmental, organizational & crew context
# Tier 1: Proximal failure modes, human factors & contributing conditions
# Tier 2: Occurred anomalies / deviations / encounters
# Tier 3: Operational outcomes / consequences (Result.*)
# Special: Primary Problem is a post-hoc analyst diagnostic label (excluded from
#          primary causal graph; evaluated in ablation).
# ---------------------------------------------------------------------------
MACRO_TO_TIER: Dict[str, int] = {
    # Tier 0 — Operational & environmental context
    "Light": 0,
    "Weather Elements / Visibility": 0,
    "Flight Conditions": 0,
    "Airspace": 0,
    "Flight Plan": 0,
    "Route In Use": 0,
    "Flight Phase": 0,
    "Aircraft Operator": 0,
    "Mission": 0,
    "Function": 0,
    "Qualification": 0,
    "Cabin Activity": 0,
    "Maintenance Status.Maintenance Type": 0,
    "Maintenance Status.Maintenance Items Involved": 0,
    "Maintenance Status.Released For Service": 0,
    "Maintenance Status.Maintenance Deferred": 0,
    "Maintenance Status.Records Complete": 0,
    "Maintenance Status.Required / Correct Doc On Board": 0,
    "Work Environment Factor": 0,
    "Cabin Lighting": 0,
    # Tier 1 — Failure modes, human factors & contributing conditions
    "Problem": 1,
    "Human Factors": 1,
    "Contributing Factors / Situations": 1,
    # Post-hoc analyst tag (placed in Tier 1 only during the ablation with Primary Problem)
    "Primary Problem": 1,
    # Tier 2 — Anomalies
    "Anomaly": 2,
    # Tier 3 — Operational outcomes / targets
    "Result": 3,
}


def get_macro_group(col: str) -> str:
    """Return the top-level ASRS macro-category for a binarized column name."""
    if col.startswith("Maintenance Status."):
        parts = col.split(".")
        return ".".join(parts[:2])
    return col.split(".", 1)[0]


def get_subcategory_group(col: str) -> str:
    """Return the immediate parent group (everything before the last dot), matching cm_building.py."""
    return ".".join(col.split(".")[:-1])


def get_tier(col: str) -> int:
    macro = get_macro_group(col)
    if macro not in MACRO_TO_TIER:
        raise ValueError(f"Unknown macro category '{macro}' for column '{col}'")
    return MACRO_TO_TIER[macro]


def load_asrs_splits(
    train_path: str = "../../data/datasets/ASRS_train.csv",
    test_path: str = "../../data/datasets/ASRS_test.csv",
    include_primary_problem: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Load preprocessed ASRS train/test binary features (excluding Narrative)."""
    df_train = pd.read_csv(train_path).drop(columns=["Narrative"])
    df_test = pd.read_csv(test_path).drop(columns=["Narrative"])

    if not include_primary_problem:
        keep_cols = [c for c in df_train.columns if not c.startswith("Primary Problem.")]
        df_train = df_train[keep_cols].copy()
        df_test = df_test[keep_cols].copy()

    nodes = list(df_train.columns)
    return df_train, df_test, nodes


def get_exclude_edges(
    nodes: List[str],
    mode: str = "tiered",
) -> Tuple[List[Tuple[int, int]], Dict[str, int]]:
    """
    Build forbidden directed edges (u_idx, v_idx) for causal discovery.

    Modes:
      - "unconstrained": no domain constraints (only self-loops forbidden implicitly).
      - "minimal_old": original paper's rules — forbid intra-subcategory edges and outgoing edges from Result.*.
      - "tiered": full 4-tier schema — forbid retro-temporal edges (tier(u) > tier(v)),
                  forbid intra-macro-category edges, and forbid any Result -> Result edges.
    """
    n = len(nodes)
    if mode == "unconstrained":
        return [], {"total_forbidden": 0, "retro_temporal": 0, "intra_group": 0, "result_outgoing": 0}

    forbidden = set()
    counts = {"retro_temporal": 0, "intra_group": 0, "result_outgoing": 0}

    if mode == "minimal_old":
        for i, j in itertools.combinations(range(n), 2):
            if get_subcategory_group(nodes[i]) == get_subcategory_group(nodes[j]):
                forbidden.add((i, j))
                forbidden.add((j, i))
                counts["intra_group"] += 2
        for i in range(n):
            if nodes[i].startswith("Result."):
                for j in range(n):
                    if i != j and (i, j) not in forbidden:
                        forbidden.add((i, j))
                        counts["result_outgoing"] += 1
    elif mode == "tiered":
        tiers = [get_tier(c) for c in nodes]
        macros = [get_macro_group(c) for c in nodes]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if tiers[i] == 3:
                    # Result nodes are causal sinks (no outgoing edges to any node including other Results)
                    forbidden.add((i, j))
                    counts["result_outgoing"] += 1
                elif tiers[i] > tiers[j]:
                    forbidden.add((i, j))
                    counts["retro_temporal"] += 1
                elif macros[i] == macros[j]:
                    # Forbid edges between indicators belonging to the same ASRS macro-category
                    forbidden.add((i, j))
                    counts["intra_group"] += 1
    else:
        raise ValueError(f"Unknown constraint mode: {mode}")

    counts["total_forbidden"] = len(forbidden)
    return sorted(forbidden), counts


def build_lingam_prior_knowledge(nodes: List[str], mode: str = "tiered") -> Optional[np.ndarray]:
    """
    Build DirectLiNGAM prior_knowledge matrix.
    In causal-learn DirectLiNGAM:
      prior_knowledge[i, j] = 0  means x_j has NO directed path to x_i (i.e. j -> i is forbidden),
      OR per causal-learn convention we verify at runtime; specifically in lingam/causal-learn:
      prior_knowledge[target, source] = 0 forbids source -> target (verified in algorithms.py).
    """
    if mode == "unconstrained":
        return None
    n = len(nodes)
    pk = np.full((n, n), -1, dtype=int)
    tiers = [get_tier(c) for c in nodes]
    # Only tier-level non-ancestral constraints are path-consistent for DirectLiNGAM
    # (forbidding i -> j whenever tier(i) > tier(j), or tier(i) == 3).
    # Note: in causal-learn DirectLiNGAM, pk[to_idx, from_idx] = 0 forbids from_idx -> to_idx.
    for src in range(n):
        for dst in range(n):
            if src == dst:
                continue
            if tiers[src] > tiers[dst] or tiers[src] == 3:
                pk[dst, src] = 0
    return pk


def enforce_tiers_and_dag(
    W: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    threshold: float = 0.0,
) -> Tuple[nx.DiGraph, Dict[str, int]]:
    """
    Convert a weighted adjacency matrix W (W[i, j] = edge i -> j) into a verified DAG,
    applying threshold, optional domain constraints, and greedy cycle-breaking if needed.
    """
    W_clean = np.array(W, dtype=np.float64, copy=True)
    np.fill_diagonal(W_clean, 0.0)
    raw_above_thr = int((np.abs(W_clean) >= threshold).sum()) if threshold > 0 else int((W_clean != 0).sum())

    if threshold > 0:
        W_clean[np.abs(W_clean) < threshold] = 0.0

    exclude_list, _ = get_exclude_edges(nodes, mode=mode)
    removed_by_constraints = 0
    for u, v in exclude_list:
        if W_clean[u, v] != 0.0:
            W_clean[u, v] = 0.0
            removed_by_constraints += 1

    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    edges_weighted = []
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if W_clean[i, j] != 0.0:
                edges_weighted.append((abs(W_clean[i, j]), W_clean[i, j], nodes[i], nodes[j]))

    # Add edges in descending order of |weight|, skipping any edge that introduces a cycle
    edges_weighted.sort(key=lambda x: -x[0])
    removed_by_cycles = 0
    for _, w_val, u_name, v_name in edges_weighted:
        G.add_edge(u_name, v_name, weight=float(w_val))
        if not nx.is_directed_acyclic_graph(G):
            G.remove_edge(u_name, v_name)
            removed_by_cycles += 1

    stats = {
        "raw_edges_above_threshold": raw_above_thr,
        "removed_by_constraints": removed_by_constraints,
        "removed_by_cycles": removed_by_cycles,
        "final_edges": G.number_of_edges(),
    }
    return G, stats


def cpdag_matrix_to_tiered_dag(
    adj: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
) -> Tuple[nx.DiGraph, Dict[str, int]]:
    """
    Convert a causal-learn GeneralGraph adjacency matrix (CPDAG) into a valid tiered DAG.
    In causal-learn GeneralGraph.graph:
      - Directed i -> j : adj[j, i] == 1 and adj[i, j] == -1
      - Undirected i - j: adj[i, j] == -1 and adj[j, i] == -1
      - Bidirected i <-> j: adj[i, j] == 1 and adj[j, i] == 1
    """
    n = len(nodes)
    exclude_set = set(get_exclude_edges(nodes, mode=mode)[0])
    tiers = [get_tier(c) for c in nodes]

    G = nx.DiGraph()
    G.add_nodes_from(nodes)

    counts = {
        "cpdag_directed_kept": 0,
        "cpdag_directed_dropped_constraint": 0,
        "cpdag_undirected_oriented_by_tier": 0,
        "cpdag_undirected_oriented_arbitrary": 0,
        "cpdag_undirected_dropped_constraint": 0,
        "dropped_for_acyclicity": 0,
    }

    # Pass 1: directed edges from CPDAG
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if adj[j, i] == 1 and adj[i, j] == -1:
                if (i, j) in exclude_set:
                    counts["cpdag_directed_dropped_constraint"] += 1
                else:
                    G.add_edge(nodes[i], nodes[j], weight=1.0, origin="cpdag_directed")
                    if not nx.is_directed_acyclic_graph(G):
                        G.remove_edge(nodes[i], nodes[j])
                        counts["dropped_for_acyclicity"] += 1
                    else:
                        counts["cpdag_directed_kept"] += 1

    # Pass 2: undirected or bidirected edges
    for i in range(n):
        for j in range(i + 1, n):
            is_undir = (adj[i, j] == -1 and adj[j, i] == -1) or (adj[i, j] == 1 and adj[j, i] == 1)
            if not is_undir:
                continue
            cand_ij = (i, j) not in exclude_set
            cand_ji = (j, i) not in exclude_set
            if not cand_ij and not cand_ji:
                counts["cpdag_undirected_dropped_constraint"] += 1
                continue
            if cand_ij and not cand_ji:
                u, v, origin = i, j, "tier_oriented"
            elif cand_ji and not cand_ij:
                u, v, origin = j, i, "tier_oriented"
            else:
                # Both allowed (same tier, different macro-groups)
                if tiers[i] < tiers[j]:
                    u, v, origin = i, j, "tier_oriented"
                elif tiers[j] < tiers[i]:
                    u, v, origin = j, i, "tier_oriented"
                else:
                    u, v, origin = i, j, "arbitrary_oriented"

            G.add_edge(nodes[u], nodes[v], weight=1.0, origin=origin)
            if not nx.is_directed_acyclic_graph(G):
                G.remove_edge(nodes[u], nodes[v])
                # Try reverse if allowed
                if cand_ij and cand_ji:
                    G.add_edge(nodes[v], nodes[u], weight=1.0, origin="arbitrary_oriented")
                    if not nx.is_directed_acyclic_graph(G):
                        G.remove_edge(nodes[v], nodes[u])
                        counts["dropped_for_acyclicity"] += 1
                    else:
                        counts["cpdag_undirected_oriented_arbitrary"] += 1
                else:
                    counts["dropped_for_acyclicity"] += 1
            else:
                if origin == "tier_oriented":
                    counts["cpdag_undirected_oriented_by_tier"] += 1
                else:
                    counts["cpdag_undirected_oriented_arbitrary"] += 1

    return G, counts


def compute_structural_stats(G: nx.DiGraph) -> Dict[str, float]:
    """Compute graph topology and schema-compliance diagnostics for a DAG."""
    nodes = list(G.nodes())
    n = len(nodes)
    m = G.number_of_edges()
    in_degs = [d for _, d in G.in_degree()]
    out_degs = [d for _, d in G.out_degree()]
    roots = [u for u, d in G.in_degree() if d == 0]
    sinks = [u for u, d in G.out_degree() if d == 0]
    result_nodes = [u for u in nodes if u.startswith("Result.")]
    non_result_nodes = [u for u in nodes if not u.startswith("Result.")]

    results_with_parents = sum(1 for r in result_nodes if G.in_degree(r) > 0)
    results_reachable = sum(
        1 for r in result_nodes if len(nx.ancestors(G, r).intersection(non_result_nodes)) > 0
    )

    # Shortest path lengths from roots/ancestors to reachable Result nodes
    path_lengths = []
    for r in result_nodes:
        ancs = nx.ancestors(G, r)
        if ancs:
            # Longest path length into r in the induced ancestor subgraph (causal chain depth)
            sub = G.subgraph(ancs | {r})
            if nx.is_directed_acyclic_graph(sub):
                path_lengths.append(nx.dag_longest_path_length(sub))

    # Schema violations
    tier_violations = 0
    intragroup_edges = 0
    result_outgoing = 0
    for u, v in G.edges():
        tu, tv = get_tier(u), get_tier(v)
        if tu == 3:
            result_outgoing += 1
        elif tu > tv:
            tier_violations += 1
        if get_macro_group(u) == get_macro_group(v):
            intragroup_edges += 1

    return {
        "n_nodes": n,
        "n_edges": m,
        "density": round(m / (n * (n - 1)), 5) if n > 1 else 0.0,
        "is_dag": bool(nx.is_directed_acyclic_graph(G)),
        "mean_in_deg": round(float(np.mean(in_degs)), 3),
        "max_in_deg": int(max(in_degs)) if in_degs else 0,
        "mean_out_deg": round(float(np.mean(out_degs)), 3),
        "max_out_deg": int(max(out_degs)) if out_degs else 0,
        "n_roots": len(roots),
        "n_sinks": len(sinks),
        "n_result_nodes": len(result_nodes),
        "n_results_with_parents": results_with_parents,
        "n_results_reachable": results_reachable,
        "mean_max_chain_depth_to_result": round(float(np.mean(path_lengths)), 3) if path_lengths else 0.0,
        "n_tier_violations": tier_violations,
        "n_intragroup_edges": intragroup_edges,
        "n_result_outgoing_edges": result_outgoing,
    }


def evaluate_out_of_sample_mechanisms(
    G: nx.DiGraph,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> Dict[str, float]:
    """
    Fit probabilistic binary causal mechanisms P(X_i | Pa(X_i)) on df_train
    and evaluate held-out predictive calibration/discrimination on df_test.
    """
    nodes = list(G.nodes())
    result_nodes = [c for c in nodes if c.startswith("Result.")]

    all_ll = []
    all_train_ll = []
    res_ll = []
    res_brier = []
    res_auroc = []
    res_f1 = []
    n_params_total = 0

    for node in nodes:
        parents = list(G.predecessors(node))
        y_tr = df_train[node].to_numpy(dtype=int)
        y_te = df_test[node].to_numpy(dtype=int)

        if len(parents) == 0:
            p_base = float(np.clip(y_tr.mean(), 1e-6, 1 - 1e-6))
            probs_tr = np.full(len(y_tr), p_base, dtype=float)
            probs = np.full(len(y_te), p_base, dtype=float)
            n_params_total += 1
        else:
            X_tr = df_train[parents].to_numpy(dtype=float)
            X_te = df_test[parents].to_numpy(dtype=float)
            clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
            clf.fit(X_tr, y_tr)
            probs_tr = np.clip(clf.predict_proba(X_tr)[:, 1], 1e-6, 1 - 1e-6)
            probs = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
            n_params_total += len(parents) + 1

        ll_tr = -float(log_loss(y_tr, probs_tr, labels=[0, 1]))
        ll = -float(log_loss(y_te, probs, labels=[0, 1]))
        all_train_ll.append(ll_tr)
        all_ll.append(ll)

        if node in result_nodes:
            res_ll.append(ll)
            res_brier.append(float(brier_score_loss(y_te, probs)))
            if len(np.unique(y_te)) == 2:
                res_auroc.append(float(roc_auc_score(y_te, probs)))
            preds = (probs >= 0.5).astype(int)
            res_f1.append(float(f1_score(y_te, preds, zero_division=0)))

    n_train = len(df_train)
    train_bic = float(np.sum(all_train_ll) * n_train - 0.5 * n_params_total * np.log(n_train))

    return {
        "test_mean_ll_all_nodes": round(float(np.mean(all_ll)), 5),
        "test_sum_ll_per_sample": round(float(np.sum(all_ll)), 3),
        "test_mean_ll_results": round(float(np.mean(res_ll)), 5),
        "test_mean_brier_results": round(float(np.mean(res_brier)), 5),
        "test_mean_auroc_results": round(float(np.mean(res_auroc)), 4) if res_auroc else 0.0,
        "test_mean_f1_results": round(float(np.mean(res_f1)), 4),
        "n_logistic_params": int(n_params_total),
        "bic_proxy": round(train_bic, 1),
    }


def fast_lmc_falsification(
    G: nx.DiGraph,
    df: pd.DataFrame,
    n_permutations: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """
    Exact QR-vectorized Local Markov Condition (LMC) permutation falsification test
    (Eulig et al. / DoWhy-GCM protocol):
    For every node i and every non-descendant non-parent j, tests X_i _|_ X_j | Pa(i)
    via Fisher-z partial correlation (alpha=0.05), and compares the violation count
    against `n_permutations` random node-relabelings of the same DAG topology.
    """
    from scipy import stats

    nodes = list(G.nodes())
    d = len(nodes)
    X = df[nodes].to_numpy(dtype=np.float64)
    n = X.shape[0]
    node_to_idx = {u: idx for idx, u in enumerate(nodes)}

    # Precompute topology: for each node idx, (parent_indices, non_descendant_indices)
    topo = []
    for idx, u in enumerate(nodes):
        parents = [node_to_idx[p] for p in G.predecessors(u)]
        desc = {node_to_idx[v] for v in nx.descendants(G, u)}
        excluded = set(parents) | desc | {idx}
        non_desc = [j for j in range(d) if j not in excluded]
        if non_desc:
            topo.append((idx, parents, np.array(non_desc, dtype=int)))

    ones = np.ones((n, 1), dtype=np.float64)

    def _count_violations(X_perm: np.ndarray) -> Tuple[int, int]:
        violated = 0
        total = 0
        for idx, parents, non_desc in topo:
            k = len(parents)
            dof = n - k - 3
            if dof <= 0:
                continue
            if k == 0:
                Z_q = ones / np.sqrt(n)
            else:
                Z = np.hstack([ones, X_perm[:, parents]])
                Z_q, _ = np.linalg.qr(Z, mode="reduced")
            # Residualize target column idx and all non-descendant columns in one BLAS call
            sub_cols = np.concatenate([[idx], non_desc])
            Y_sub = X_perm[:, sub_cols]
            R = Y_sub - Z_q @ (Z_q.T @ Y_sub)
            r_i = R[:, 0]
            R_nd = R[:, 1:]
            norm_i = np.linalg.norm(r_i)
            norms_nd = np.linalg.norm(R_nd, axis=0)
            valid = (norm_i > 1e-12) & (norms_nd > 1e-12)
            total += len(non_desc)
            if not np.any(valid):
                continue
            corrs = np.clip((r_i @ R_nd[:, valid]) / (norm_i * norms_nd[valid]), -0.999999, 0.999999)
            z_stats = np.abs(0.5 * np.log((1.0 + corrs) / (1.0 - corrs))) * np.sqrt(dof)
            pvals = 2.0 * (1.0 - stats.norm.cdf(z_stats))
            violated += int(np.sum(pvals < alpha))
        return violated, total

    v_obs, total_lmcs = _count_violations(X)
    rng = np.random.default_rng(seed)
    perm_viols = []
    for _ in range(n_permutations):
        perm = rng.permutation(d)
        vp, _ = _count_violations(X[:, perm])
        perm_viols.append(vp)

    # p-value: fraction of random permutations with <= observed violations
    p_val = float((1 + sum(1 for vp in perm_viols if vp <= v_obs)) / (n_permutations + 1))
    better_pct = round(100.0 * sum(1 for vp in perm_viols if v_obs < vp) / max(1, n_permutations), 1)
    return {
        "gcm_lmc_violated": int(v_obs),
        "gcm_lmc_total": int(total_lmcs),
        "gcm_lmc_violation_pct": round(100.0 * v_obs / max(1, total_lmcs), 2),
        "gcm_lmc_perm_mean": round(float(np.mean(perm_viols)), 1),
        "gcm_falsification_pvalue": round(p_val, 4),
        "gcm_better_than_perm_pct": better_pct,
        "gcm_falsified": bool(p_val > 0.05),
    }


def evaluate_dowhy_gcm(
    G: nx.DiGraph,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    evaluate_structure: bool = True,
    max_num_samples: int = 800,
) -> Dict[str, Optional[float]]:
    """
    Fit DoWhy-GCM on df_train using standardized binary mechanisms
    (EmpiricalDistribution for roots, LogisticRegression ClassifierFCM for non-roots)
    so structural comparisons across thresholds/algorithms are fair and fast,
    and run gcm.evaluate_causal_model on held-out df_test + vectorized LMC falsification.
    """
    df_tr_str = df_train[list(G.nodes())].astype("string")
    df_te_str = df_test[list(G.nodes())].astype("string")
    if max_num_samples > 0 and len(df_te_str) > max_num_samples:
        df_te_str = df_te_str.sample(n=max_num_samples, random_state=42).reset_index(drop=True)

    cm = gcm.StructuralCausalModel(G.copy())
    for node in G.nodes():
        if G.in_degree(node) == 0:
            cm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
        else:
            cm.set_causal_mechanism(
                node, gcm.ClassifierFCM(gcm.ml.create_logistic_regression_classifier())
            )
    gcm.fit(cm, df_tr_str)

    cfg = gcm.model_evaluation.EvaluateCausalModelConfig(
        mechanism_evaluation_kfolds=2,
        n_jobs=-1,
    )
    # Note: dowhy 0.12 has a pandas indexing bug when max_num_samples > 0; pass -1 on full df_te_str.
    # Wrap mechanism evaluation with fallback in case a rare ~1% indicator has 0 positives in one CV fold.
    try:
        ev = gcm.evaluate_causal_model(
            cm,
            df_te_str,
            max_num_samples=-1,
            evaluate_causal_mechanisms=True,
            compare_mechanism_baselines=False,
            evaluate_invertibility_assumptions=False,
            evaluate_overall_kl_divergence=True,
            evaluate_causal_structure=False,
            config=cfg,
        )
    except ValueError:
        ev = gcm.evaluate_causal_model(
            cm,
            df_te_str,
            max_num_samples=-1,
            evaluate_causal_mechanisms=False,
            compare_mechanism_baselines=False,
            evaluate_invertibility_assumptions=False,
            evaluate_overall_kl_divergence=True,
            evaluate_causal_structure=False,
            config=cfg,
        )

    result_crps = []
    for node, perf in (ev.mechanism_performances or {}).items():
        if node.startswith("Result.") and getattr(perf, "crps", None) is not None:
            result_crps.append(float(perf.crps))

    out: Dict[str, Optional[float]] = {
        "gcm_kl_divergence": round(float(ev.overall_kl_divergence), 6)
        if ev.overall_kl_divergence is not None
        else None,
        "gcm_mean_crps_results": round(float(np.mean(result_crps)), 5) if result_crps else None,
    }

    if evaluate_structure:
        out.update(fast_lmc_falsification(G, df_test, n_permutations=50, alpha=0.05, seed=42))
    return out


def compare_dags(G_ref: nx.DiGraph, G_other: nx.DiGraph) -> Dict[str, float]:
    """Compare G_other against G_ref: exact edge diffs, reversals, SHD, F1, skeleton F1."""
    E_ref = set(G_ref.edges())
    E_oth = set(G_other.edges())

    common = E_ref & E_oth
    only_ref = E_ref - E_oth
    only_oth = E_oth - E_ref

    reversed_edges = {(u, v) for (u, v) in only_oth if (v, u) in only_ref}
    truly_added = only_oth - reversed_edges
    truly_removed = {(u, v) for (u, v) in only_ref if (v, u) not in only_oth}

    # Standard Structural Hamming Distance: additions + deletions + reversals
    shd = len(truly_added) + len(truly_removed) + len(reversed_edges)

    prec = len(common) / len(E_oth) if E_oth else (1.0 if not E_ref else 0.0)
    rec = len(common) / len(E_ref) if E_ref else (1.0 if not E_oth else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Undirected skeleton F1
    S_ref = {tuple(sorted(e)) for e in E_ref}
    S_oth = {tuple(sorted(e)) for e in E_oth}
    s_common = len(S_ref & S_oth)
    s_prec = s_common / len(S_oth) if S_oth else 0.0
    s_rec = s_common / len(S_ref) if S_ref else 0.0
    s_f1 = (2 * s_prec * s_rec / (s_prec + s_rec)) if (s_prec + s_rec) > 0 else 0.0

    return {
        "ref_edges": len(E_ref),
        "other_edges": len(E_oth),
        "common_edges": len(common),
        "added_edges": len(truly_added),
        "removed_edges": len(truly_removed),
        "reversed_edges": len(reversed_edges),
        "shd": int(shd),
        "edge_precision": round(prec, 4),
        "edge_recall": round(rec, 4),
        "edge_f1": round(f1, 4),
        "skeleton_f1": round(s_f1, 4),
    }
