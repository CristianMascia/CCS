"""
Point 5 — Synthetic Aviation-Like Ground-Truth Causal Domain for RQ0 (Sanity Check) and RQ2 (Stress Tests).

Addresses Reviewer 3.2:
  - Mirrors the 4-tier ASRS structure (35 binary variables):
      * Tier 0 (C0..C5, 6 nodes): Operational context (C0..C2 nominal high-prevalence context,
        C3..C5 rare adverse context) -> enables a genuine in-support `nominal` baseline!
      * Tier 1 (F0..F13, 14 nodes): Faults / human factors / contributing triggers.
      * Tier 2 (A0..A9, 10 nodes): Intermediate anomalies.
      * Tier 3 (R0..R4, 5 nodes): Operational results / hazards.
  - Replaces the old deterministic AND + 0.5-threshold artifact with a genuine probabilistic
    noisy-OR / logistic binary SCM where noise eta in [0.0, 0.30] acts immediately for any eta > 0
    (with eta = 0.0 serving as the exact ideal anchor!).
  - Generates paired structured + narrative evaluation cohorts:
      Valid, Invalid_Random, Invalid_ResultSwap, Invalid_AnomalySwap, Invalid_NarrativeInverted.
  - Provides controlled DAG structural misspecification operators (deletion, addition, reversal,
    unobserved confounders) preserving acyclicity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np


def synthetic_tier(node: str) -> int:
    if node.startswith("C"):
        return 0
    if node.startswith("F"):
        return 1
    if node.startswith("A"):
        return 2
    if node.startswith("R"):
        return 3
    raise ValueError(f"Unknown synthetic node prefix: {node}")


def synthetic_macro_group(node: str) -> str:
    return node[0]  # 'C', 'F', 'A', 'R'


@dataclass
class SyntheticGroundTruth:
    G: nx.DiGraph
    nodes: List[str]
    node_to_idx: Dict[str, int]
    tiers: np.ndarray
    base_probs: Dict[str, float]        # Bernoulli base probability for root nodes
    edge_weights: Dict[Tuple[str, str], float]  # Positive logistic weights for edges
    intercepts: Dict[str, float]        # Logistic intercept per non-root node
    x_nominal: np.ndarray               # In-support nominal operating profile (C0..C2 = 1, rest 0)


def generate_synthetic_ground_truth(seed: int = 42) -> SyntheticGroundTruth:
    """Build a 35-node 4-tier binary aviation-inspired ground-truth SCM."""
    rng = np.random.default_rng(seed)

    c_nom = [f"C{i}" for i in range(3)]      # Nominal context (high base rate ~0.80)
    c_adv = [f"C{i}" for i in range(3, 6)]   # Adverse context (low base rate ~0.18)
    f_nodes = [f"F{i}" for i in range(14)]   # Tier 1 triggers / faults
    a_nodes = [f"A{i}" for i in range(10)]   # Tier 2 anomalies
    r_nodes = [f"R{i}" for i in range(5)]    # Tier 3 operational results
    nodes = c_nom + c_adv + f_nodes + a_nodes + r_nodes
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    tiers = np.array([synthetic_tier(n) for n in nodes], dtype=int)

    G = nx.DiGraph()
    G.add_nodes_from(nodes)

    base_probs: Dict[str, float] = {}
    edge_weights: Dict[Tuple[str, str], float] = {}
    intercepts: Dict[str, float] = {}

    for c in c_nom:
        base_probs[c] = float(rng.uniform(0.75, 0.85))
    for c in c_adv:
        base_probs[c] = float(rng.uniform(0.14, 0.22))

    # Tier 1 (F): ~half are root faults, ~half can be triggered by adverse context C3..C5
    for idx, f in enumerate(f_nodes):
        if idx < 8:
            base_probs[f] = float(rng.uniform(0.12, 0.20))
        else:
            p_c = str(rng.choice(c_adv))
            G.add_edge(p_c, f)
            edge_weights[(p_c, f)] = 3.2
            intercepts[f] = -2.2
            base_probs[f] = 0.12

    # Tier 2 (A): each anomaly has 2 parents from F (plus occasionally 1 adverse C)
    # Assign parents with structured diversity so anomalies have distinct signatures
    for idx, a in enumerate(a_nodes):
        f_parents = list(rng.choice(f_nodes, size=2, replace=False))
        for fp in f_parents:
            G.add_edge(str(fp), a)
            edge_weights[(str(fp), a)] = 3.8
        if idx % 3 == 0:
            cp = str(rng.choice(c_adv))
            G.add_edge(cp, a)
            edge_weights[(cp, a)] = 2.6
        # Activated strongly when >=1 parent is active (noisy-OR-like logistic mechanism)
        intercepts[a] = -3.4
        base_probs[a] = 0.05

    # Tier 3 (R): each Result has 2-3 distinct Anomaly parents + 1 direct F parent
    # Ensure every Result has distinct parent sets so Result-Swap is well-defined
    perm_a = list(rng.permutation(a_nodes))
    for idx, r in enumerate(r_nodes):
        # 2 primary disjoint anomalies + 1 optional shared anomaly
        a_pars = [str(perm_a[(2 * idx) % len(a_nodes)]), str(perm_a[(2 * idx + 1) % len(a_nodes)])]
        if idx % 2 == 0:
            extra_a = str(perm_a[(2 * idx + 2) % len(a_nodes)])
            if extra_a not in a_pars:
                a_pars.append(extra_a)
        for ap in a_pars:
            G.add_edge(ap, r)
            edge_weights[(ap, r)] = 4.0
        # Add 1 direct F trigger (preferring an F not already parent of a_pars for clear direct signal)
        existing_f = set()
        for ap in a_pars:
            existing_f.update(G.predecessors(ap))
        cand_f = [f for f in f_nodes if f not in existing_f]
        fp = str(rng.choice(cand_f if cand_f else f_nodes))
        G.add_edge(fp, r)
        edge_weights[(fp, r)] = 3.4
        intercepts[r] = -3.6
        base_probs[r] = 0.05

    x_nom = np.zeros(len(nodes), dtype=np.float64)
    for c in c_nom:
        x_nom[node_to_idx[c]] = 1.0

    return SyntheticGroundTruth(
        G=G,
        nodes=nodes,
        node_to_idx=node_to_idx,
        tiers=tiers,
        base_probs=base_probs,
        edge_weights=edge_weights,
        intercepts=intercepts,
        x_nominal=x_nom,
    )


def _node_clean_prob(gt: SyntheticGroundTruth, node: str, X_parents: np.ndarray, parents: List[str], sharp: bool = False) -> np.ndarray:
    """
    Clean conditional probability P_0(node = 1 | Pa(node)).
    If sharp=True (eta=0 ideal anchor), uses exact deterministic noisy-OR (any parent active -> 1, else 0).
    Otherwise uses calibrated logistic mechanism P_0 = sigmoid(intercept + sum w_i x_i),
    or exact noisy-OR mixed with symmetric bit-flip noise eta.
    """
    if sharp:
        return (X_parents.sum(axis=1) >= 1).astype(np.float64)
    logits = np.full(len(X_parents), gt.intercepts[node], dtype=np.float64)
    for k, p in enumerate(parents):
        logits += gt.edge_weights[(p, node)] * X_parents[:, k]
    return 1.0 / (1.0 + np.exp(-logits))


def sample_observational_data(
    gt: SyntheticGroundTruth,
    n_samples: int,
    eta: float = 0.0,
    seed: int = 42,
    use_noisy_or: bool = True,
) -> np.ndarray:
    """
    Sample N observational events from the ground-truth SCM with genuine symmetric bit-flip
    mechanism noise eta in [0.0, 0.5).
    At eta = 0.0 (use_noisy_or=True): exact deterministic causal rules (ideal upper bound).
    For any eta > 0.0: every non-root node flips with exact probability eta (NO 0.5 threshold artifact!).
    """
    rng = np.random.default_rng(seed)
    d = len(gt.nodes)
    X = np.zeros((n_samples, d), dtype=np.float64)
    topo = list(nx.topological_sort(gt.G))

    for u in topo:
        j = gt.node_to_idx[u]
        pars = list(gt.G.predecessors(u))
        if not pars:
            p_vec = np.full(n_samples, gt.base_probs[u], dtype=np.float64)
        else:
            p_idx = [gt.node_to_idx[p] for p in pars]
            p_clean = _node_clean_prob(gt, u, X[:, p_idx], pars, sharp=use_noisy_or)
            # Symmetric channel noise: P_eta = (1 - eta) * P_clean + eta * (1 - P_clean)
            p_vec = (1.0 - eta) * p_clean + eta * (1.0 - p_clean)
        X[:, j] = (rng.random(n_samples) < p_vec).astype(np.float64)
    return X


class OracleNoisyORSCM:
    """Exact ground-truth SCM (analytical P_eta(node=1 | do(Pa))) used as the ideal upper-bound anchor."""

    def __init__(self, gt: SyntheticGroundTruth, eta: float = 0.0, use_noisy_or: bool = True):
        self.gt = gt
        self.G = gt.G
        self.nodes = gt.nodes
        self.node_to_idx = gt.node_to_idx
        self.tiers = gt.tiers
        self.eta = float(eta)
        self.use_noisy_or = use_noisy_or
        self.base_rates: Dict[str, float] = {}
        # Estimate true observational marginals on a large MC draw
        X_ref = sample_observational_data(gt, n_samples=10000, eta=eta, seed=999, use_noisy_or=use_noisy_or)
        for i, n in enumerate(self.nodes):
            self.base_rates[n] = float(np.clip(X_ref[:, i].mean(), 1e-6, 1.0 - 1e-6))

    def predict_node_prob_direct(self, node: str, X_events: np.ndarray) -> np.ndarray:
        pars = list(self.G.predecessors(node))
        if not pars:
            return np.full(len(X_events), self.gt.base_probs[node], dtype=np.float64)
        p_idx = [self.node_to_idx[p] for p in pars]
        p_clean = _node_clean_prob(self.gt, node, X_events[:, p_idx], pars, sharp=self.use_noisy_or)
        return (1.0 - self.eta) * p_clean + self.eta * (1.0 - self.eta) * 0.0 + self.eta * (1.0 - p_clean)


def generate_evaluation_cohorts(
    gt: SyntheticGroundTruth,
    n_per_cohort: int = 120,
    seed: int = 123,
) -> Dict[str, Dict[str, object]]:
    """
    Generate 5 paired structured + narrative evaluation cohorts from the ground-truth domain:
      1. Valid:                     coherent S/F -> A -> R chain + coherent narrative (L=1 & L=2 edges)
      2. Invalid_Random:            random active features + random cross-tier narrative edges
      3. Invalid_ResultSwap:        valid S/F -> A, but Result swapped to an unsupported R_j
      4. Invalid_AnomalySwap:       valid S/F and R_k, but intermediate Anomalies A swapped to unsupported A_j
      5. Invalid_NarrativeInverted: EXACT same structured event as Valid, but reversed narrative edges (v -> u)
    """
    rng = np.random.default_rng(seed)
    d = len(gt.nodes)
    c_nom = [n for n in gt.nodes if n in ("C0", "C1", "C2")]
    c_adv = [n for n in gt.nodes if n in ("C3", "C4", "C5")]
    f_nodes = [n for n in gt.nodes if n.startswith("F")]
    a_nodes = [n for n in gt.nodes if n.startswith("A")]
    r_nodes = [n for n in gt.nodes if n.startswith("R")]
    idx = gt.node_to_idx

    X_valid = np.zeros((n_per_cohort, d), dtype=np.float64)
    X_rswap = np.zeros((n_per_cohort, d), dtype=np.float64)
    X_aswap = np.zeros((n_per_cohort, d), dtype=np.float64)
    X_rand = np.zeros((n_per_cohort, d), dtype=np.float64)

    nar_valid: List[List[Tuple[str, str]]] = []
    nar_rand: List[List[Tuple[str, str]]] = []
    nar_inv: List[List[Tuple[str, str]]] = []

    for i in range(n_per_cohort):
        # Pick 1 target Result R_k and construct a genuinely valid causal chain for it
        r = str(rng.choice(r_nodes))
        r_a_pars = [p for p in gt.G.predecessors(r) if p.startswith("A")]
        r_f_pars = [p for p in gt.G.predecessors(r) if p.startswith("F")]

        # Activate 1 or 2 anomaly parents of r and 1 fault parent of each active anomaly
        k_a = int(rng.integers(1, min(2, len(r_a_pars)) + 1))
        act_a = list(rng.choice(r_a_pars, size=k_a, replace=False))
        act_f: List[str] = []
        chain_edges: List[Tuple[str, str]] = []

        for a in act_a:
            a_f_pars = [p for p in gt.G.predecessors(a) if p.startswith("F")]
            if a_f_pars:
                fp = str(rng.choice(a_f_pars))
                act_f.append(fp)
                chain_edges.append((fp, a))
                # Include a realistic 2-hop mediated claim F -> R on ~50% of events
                if rng.random() < 0.5:
                    chain_edges.append((fp, r))
            chain_edges.append((a, r))

        # Optionally activate a direct F parent of r
        if r_f_pars and rng.random() < 0.4:
            fp_dir = str(rng.choice(r_f_pars))
            act_f.append(fp_dir)
            chain_edges.append((fp_dir, r))

        # Populate nominal context C0..C2 (with realistic 85% prevalence)
        ev = np.zeros(d, dtype=np.float64)
        for c in c_nom:
            if rng.random() < 0.85:
                ev[idx[c]] = 1.0
        # If an active F has a C_adv parent, occasionally activate it
        for fp in set(act_f):
            ev[idx[fp]] = 1.0
            c_pars = [p for p in gt.G.predecessors(fp) if p in c_adv]
            for cp in c_pars:
                if rng.random() < 0.6:
                    ev[idx[cp]] = 1.0
        for a in act_a:
            ev[idx[a]] = 1.0
        ev[idx[r]] = 1.0

        # Deduplicate narrative edges (typically 2-4 edges)
        dedup_edges = list(dict.fromkeys(chain_edges))[:4]
        X_valid[i] = ev
        nar_valid.append(dedup_edges)
        nar_inv.append([(v, u) for (u, v) in dedup_edges])

        # Invalid_ResultSwap: keep C/F/A identical, swap R to an unsupported Result
        ev_rs = ev.copy()
        ev_rs[[idx[rn] for rn in r_nodes]] = 0.0
        unsupported_r = [
            rn
            for rn in r_nodes
            if rn != r
            and not any(ev[idx[p]] == 1.0 for p in gt.G.predecessors(rn))
        ]
        r_bad = str(rng.choice(unsupported_r if unsupported_r else [rn for rn in r_nodes if rn != r]))
        ev_rs[idx[r_bad]] = 1.0
        X_rswap[i] = ev_rs

        # Invalid_AnomalySwap: keep C/F and R identical, replace A with anomalies unsupported by active F
        ev_as = ev.copy()
        ev_as[[idx[an] for an in a_nodes]] = 0.0
        unsupported_a = [
            an
            for an in a_nodes
            if an not in r_a_pars and not any(ev[idx[p]] == 1.0 for p in gt.G.predecessors(an))
        ]
        if len(unsupported_a) >= k_a:
            bad_a = list(rng.choice(unsupported_a, size=k_a, replace=False))
        else:
            fallback_a = [an for an in a_nodes if an not in act_a]
            bad_a = list(rng.choice(fallback_a, size=k_a, replace=False))
        for ba in bad_a:
            ev_as[idx[str(ba)]] = 1.0
        X_aswap[i] = ev_as

        # Invalid_Random: random active features matching realistic sparsity + random cross-macro edges
        ev_rn = np.zeros(d, dtype=np.float64)
        for c in c_nom:
            if rng.random() < 0.5:
                ev_rn[idx[c]] = 1.0
        for c in c_adv:
            if rng.random() < 0.25:
                ev_rn[idx[c]] = 1.0
        for fp in rng.choice(f_nodes, size=max(1, len(set(act_f))), replace=False):
            ev_rn[idx[str(fp)]] = 1.0
        for an in rng.choice(a_nodes, size=k_a, replace=False):
            ev_rn[idx[str(an)]] = 1.0
        ev_rn[idx[str(rng.choice(r_nodes))]] = 1.0
        X_rand[i] = ev_rn

        k_e = max(2, len(dedup_edges))
        r_edges: List[Tuple[str, str]] = []
        attempts = 0
        while len(r_edges) < k_e and attempts < 100:
            attempts += 1
            u, v = rng.choice(gt.nodes, size=2, replace=False)
            if synthetic_macro_group(str(u)) != synthetic_macro_group(str(v)) and (str(u), str(v)) not in r_edges:
                r_edges.append((str(u), str(v)))
        nar_rand.append(r_edges)

    return {
        "Valid": {"X": X_valid, "nar_edges": nar_valid},
        "Invalid_Random": {"X": X_rand, "nar_edges": nar_rand},
        "Invalid_ResultSwap": {"X": X_rswap, "nar_edges": nar_valid},
        "Invalid_AnomalySwap": {"X": X_aswap, "nar_edges": nar_valid},
        "Invalid_NarrativeInverted": {"X": X_valid.copy(), "nar_edges": nar_inv},
    }


# ---------------------------------------------------------------------------
# Controlled Structural Misspecification Operators (all preserve DAG property)
# ---------------------------------------------------------------------------
def corrupt_dag_delete(G: nx.DiGraph, frac: float, seed: int = 42) -> nx.DiGraph:
    G_new = G.copy()
    edges = list(G_new.edges())
    k = int(round(frac * len(edges)))
    if k > 0:
        rng = np.random.default_rng(seed)
        drop_idx = rng.choice(len(edges), size=min(k, len(edges)), replace=False)
        for i in drop_idx:
            G_new.remove_edge(*edges[i])
    return G_new


def corrupt_dag_add(G: nx.DiGraph, frac: float, seed: int = 42) -> nx.DiGraph:
    """Add `frac * |E|` spurious valid-tier cross-macro edges (preserving acyclicity)."""
    G_new = G.copy()
    nodes = list(G_new.nodes())
    candidates = [
        (u, v)
        for u in nodes
        for v in nodes
        if u != v
        and not G_new.has_edge(u, v)
        and synthetic_tier(u) < synthetic_tier(v)
        and synthetic_macro_group(u) != synthetic_macro_group(v)
    ]
    k = int(round(frac * G.number_of_edges()))
    if k > 0 and candidates:
        rng = np.random.default_rng(seed)
        add_idx = rng.choice(len(candidates), size=min(k, len(candidates)), replace=False)
        for i in add_idx:
            G_new.add_edge(*candidates[i])
    return G_new


def corrupt_dag_reverse(G: nx.DiGraph, frac: float, seed: int = 42) -> nx.DiGraph:
    """Reverse up to `frac * |E|` edges while strictly maintaining acyclicity."""
    G_new = G.copy()
    edges = list(G_new.edges())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(edges))
    target_k = int(round(frac * len(edges)))
    reversed_cnt = 0
    for i in order:
        if reversed_cnt >= target_k:
            break
        u, v = edges[i]
        if not G_new.has_edge(u, v):
            continue
        G_new.remove_edge(u, v)
        G_new.add_edge(v, u)
        if nx.is_directed_acyclic_graph(G_new):
            reversed_cnt += 1
        else:
            G_new.remove_edge(v, u)
            G_new.add_edge(u, v)
    return G_new


def corrupt_dag_confounders(G: nx.DiGraph, n_hide: int) -> Tuple[nx.DiGraph, List[str]]:
    """
    Simulate unobserved confounding by hiding the top `n_hide` highest-out-degree Tier-1
    shared root causes from the causal model (removing all their incident edges so they
    act as latent unmeasured confounders).
    """
    G_new = G.copy()
    if n_hide <= 0:
        return G_new, []
    f_nodes = [n for n in G.nodes() if n.startswith("F")]
    f_sorted = sorted(f_nodes, key=lambda n: (-G.out_degree(n), n))
    hidden = f_sorted[:n_hide]
    for h in hidden:
        G_new.remove_edges_from(list(G_new.in_edges(h)) + list(G_new.out_edges(h)))
    return G_new, hidden
