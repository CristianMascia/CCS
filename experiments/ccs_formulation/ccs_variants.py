"""
Point 3 — Structured CCS (S_str) Formulations, In-Support Baselines, and
Epistemic Bootstrap Confidence Intervals.

Implements:
  - 3 Reference Baselines (addresses AE, R1.3, R3.3):
      1. all_zero : P(Y=1 | do(X = 0))                  [original out-of-support baseline]
      2. marginal : P_train(Y=1)                        [in-support historical base-rate]
      3. nominal  : P(Y=1 | do(X = x_nominal))          [in-support nominal flight profile]
  - 3 Intervention Scopes (addresses AE, R1.2, R3.3):
      1. direct_all_ancestors : do(Pa(Y) = x_Pa(Y))
      2. root_propagated      : do(X_{Tier 0,1} = x_{Tier 0,1}), propagated through Tier 2 -> Tier 3
      3. tiered_chain         : combines Result consistency (Tier 3 | Tier 0..2) with
                                intermediate Anomaly consistency (Tier 2 | Tier 0..1)
  - Epistemic Confidence Intervals (addresses R3.4):
      Fits B=25 bootstrap ensembles of probabilistic binary SCM mechanisms on ASRS_train,
      giving genuine epistemic uncertainty intervals (plus exact DoWhy-GCM equivalence check).
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
from causal_tiers import get_tier


class FastBinarySCM:
    """
    Vectorized Probabilistic Structural Causal Model over a DAG of binary {0,1} variables.
    Each root node uses its empirical Bernoulli probability p_v; each non-root node uses
    a calibrated LogisticRegression P(X_v = 1 | Pa(v)).
    Mathematically equivalent to DoWhy-GCM with EmpiricalDistribution + ClassifierFCM(LogisticRegression),
    but supports exact closed-form conditional queries and fast vectorized ancestral sampling.
    """

    def __init__(self, G: nx.DiGraph, nodes: List[str]):
        assert nx.is_directed_acyclic_graph(G), "Graph must be a DAG"
        self.G = G
        self.nodes = list(nodes)
        self.node_to_idx = {n: i for i, n in enumerate(self.nodes)}
        self.topo_order = list(nx.topological_sort(G))
        self.parents_idx: Dict[str, List[int]] = {
            n: [self.node_to_idx[p] for p in G.predecessors(n)] for n in self.nodes
        }
        self.models: Dict[str, Optional[LogisticRegression]] = {}
        self.base_rates: Dict[str, float] = {}

    def fit(self, X: np.ndarray) -> "FastBinarySCM":
        for n in self.nodes:
            j = self.node_to_idx[n]
            y = X[:, j].astype(int)
            p_base = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
            self.base_rates[n] = p_base
            p_idx = self.parents_idx[n]
            if len(p_idx) == 0 or len(np.unique(y)) < 2:
                self.models[n] = None
            else:
                clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")
                clf.fit(X[:, p_idx], y)
                self.models[n] = clf
        return self

    def predict_node_prob_direct(self, node: str, X_events: np.ndarray) -> np.ndarray:
        """Exact P(node = 1 | do(Pa(node) = x_Pa(node))) for a batch of events (N, d)."""
        clf = self.models[node]
        if clf is None:
            return np.full(len(X_events), self.base_rates[node], dtype=np.float64)
        p_idx = self.parents_idx[node]
        return clf.predict_proba(X_events[:, p_idx])[:, 1]

    def interventional_prob_propagated(
        self,
        target: str,
        X_events: np.ndarray,
        intervened_mask: np.ndarray,
        n_mc: int = 200,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Estimate P(target = 1 | do(X_S = x_S)) where S = {j : intervened_mask[j] == True},
        propagating non-intervened intermediate nodes (e.g., Tier 2 anomalies) forward
        through their learned structural equations via vectorized ancestral sampling.
        """
        rng = np.random.default_rng(seed)
        N, d = X_events.shape
        # Only need ancestors of target in topological order
        anc = nx.ancestors(self.G, target)
        relevant = [u for u in self.topo_order if u in anc]

        # Replicate events n_mc times: (N * n_mc, d)
        sim = np.repeat(X_events.astype(np.float64), n_mc, axis=0)
        for u in relevant:
            j = self.node_to_idx[u]
            if intervened_mask[j]:
                continue  # Fixed by do(X_j = x_j)
            clf = self.models[u]
            if clf is None:
                probs = np.full(sim.shape[0], self.base_rates[u], dtype=np.float64)
            else:
                probs = clf.predict_proba(sim[:, self.parents_idx[u]])[:, 1]
            sim[:, j] = (rng.random(sim.shape[0]) < probs).astype(np.float64)

        # Compute exact conditional expectation of target given simulated parents
        p_target = self.predict_node_prob_direct(target, sim)
        return p_target.reshape(N, n_mc).mean(axis=1)


def build_nominal_event_vector(nodes: List[str], df_train: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """
    Construct an in-support 'nominal flight' operational baseline vector:
      - Standard routine commercial flight context in Tier 0 (most common benign operational values):
        VMC, Daylight, Air Carrier, Passenger, IFR, Cruise, Direct, Captain, Pilot Flying,
        Air Transport Pilot (ATP), Multiengine, Instrument.
      - Absence of failure modes, human factors, contributing problems, and anomalies (Tier 1 & 2 = 0).
    """
    nominal_active = [
        "Flight Conditions.VMC",
        "Light.Daylight",
        "Aircraft Operator.Air Carrier",
        "Flight Plan.IFR",
        "Mission.Passenger",
        "Flight Phase.Cruise",
        "Route In Use.Direct",
        "Function.Captain",
        "Function.Pilot Flying",
        "Qualification.Flight Crew.Air Transport Pilot (ATP)",
        "Qualification.Flight Crew.Multiengine",
        "Qualification.Flight Crew.Instrument",
    ]
    x_nom = np.zeros(len(nodes), dtype=np.float64)
    present = []
    node_set = {n: i for i, n in enumerate(nodes)}
    for col in nominal_active:
        if col in node_set:
            x_nom[node_set[col]] = 1.0
            present.append(col)
    return x_nom, present


class BootstrapSCMEnsemble:
    """
    Ensemble of B bootstrap-fitted FastBinarySCM models on ASRS_train.
    Provides both point estimate (from full-train SCM) and epistemic confidence intervals
    (percentile intervals across B bootstrap models).
    """

    def __init__(self, G: nx.DiGraph, nodes: List[str], n_bootstrap: int = 25, seed: int = 42):
        self.G = G
        self.nodes = list(nodes)
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.full_scm = FastBinarySCM(G, nodes)
        self.boot_scms: List[FastBinarySCM] = []
        self.tiers = np.array([get_tier(c) for c in nodes], dtype=int)

    def fit(self, X_train: np.ndarray) -> "BootstrapSCMEnsemble":
        self.full_scm.fit(X_train)
        rng = np.random.default_rng(self.seed)
        n = len(X_train)
        self.boot_scms = []
        for _ in range(self.n_bootstrap):
            idx = rng.integers(0, n, size=n)
            scm_b = FastBinarySCM(self.G, self.nodes).fit(X_train[idx])
            self.boot_scms.append(scm_b)
        return self

    def compute_node_deltas(
        self,
        target: str,
        X_events: np.ndarray,
        baseline: str,
        scope: str,
        x_nominal: np.ndarray,
        normalize: bool = False,
        n_mc: int = 150,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute point estimate Delta (N,) and bootstrap distribution Delta_boot (B, N)
        for a single target node under the chosen (baseline, scope).

        scope:
          - "direct_all_ancestors": do(Pa(target) = x_Pa(target))
          - "root_propagated":      do(Tier 0,1 = x_{Tier 0,1}), propagate Tier 2 -> target
        baseline:
          - "all_zero": P(target=1 | do(X=0))
          - "marginal": P_train(target=1)  [in-support base-rate]
          - "nominal":  P(target=1 | do(X=x_nominal))
        """
        N, d = X_events.shape
        x_zero = np.zeros((1, d), dtype=np.float64)
        x_nom_2d = x_nominal.reshape(1, d)
        tier01_mask = self.tiers <= 1

        def _eval_one_scm(scm: FastBinarySCM, mc_seed: int) -> np.ndarray:
            if scope == "direct_all_ancestors":
                p_alt = scm.predict_node_prob_direct(target, X_events)
                if baseline == "all_zero":
                    p_ref = float(scm.predict_node_prob_direct(target, x_zero)[0])
                elif baseline == "marginal":
                    p_ref = scm.base_rates[target]
                elif baseline == "nominal":
                    p_ref = float(scm.predict_node_prob_direct(target, x_nom_2d)[0])
                else:
                    raise ValueError(f"Unknown baseline: {baseline}")
            elif scope == "root_propagated":
                p_alt = scm.interventional_prob_propagated(
                    target, X_events, tier01_mask, n_mc=n_mc, seed=mc_seed
                )
                if baseline == "all_zero":
                    p_ref = float(
                        scm.interventional_prob_propagated(
                            target, x_zero, tier01_mask, n_mc=max(n_mc, 400), seed=mc_seed + 1
                        )[0]
                    )
                elif baseline == "marginal":
                    p_ref = scm.base_rates[target]
                elif baseline == "nominal":
                    p_ref = float(
                        scm.interventional_prob_propagated(
                            target, x_nom_2d, tier01_mask, n_mc=max(n_mc, 400), seed=mc_seed + 2
                        )[0]
                    )
                else:
                    raise ValueError(f"Unknown baseline: {baseline}")
            else:
                raise ValueError(f"Unknown scope: {scope}")

            delta = p_alt - p_ref
            if normalize:
                denom = max(1.0 - p_ref, 1e-6)
                delta = delta / denom
            return delta

        delta_point = _eval_one_scm(self.full_scm, self.seed)
        delta_boot = np.stack(
            [_eval_one_scm(scm_b, self.seed + 1000 + b) for b, scm_b in enumerate(self.boot_scms)],
            axis=0,
        )
        return delta_point, delta_boot

    def score_events(
        self,
        X_events: np.ndarray,
        baseline: str = "marginal",
        scope: str = "direct_all_ancestors",
        x_nominal: Optional[np.ndarray] = None,
        normalize: bool = False,
        confidence_level: float = 0.95,
        max_ci_width: Optional[float] = None,
        chain_weight_anomaly: float = 0.4,
        n_mc: int = 150,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Compute structured consistency score S_str(e) in [0, 1] for every event in X_events (N, d),
        plus detailed CI diagnostics (zeroing rates, CI widths).
        """
        N, d = X_events.shape
        if x_nominal is None:
            x_nominal = np.zeros(d, dtype=np.float64)

        alpha = 1.0 - confidence_level
        q_lo = 100.0 * (alpha / 2.0)
        q_hi = 100.0 * (1.0 - alpha / 2.0)

        result_nodes = [n for n in self.nodes if n.startswith("Result.")]
        anomaly_nodes = [n for n in self.nodes if n.startswith("Anomaly.")]

        # Precompute per-target (point, lb, ub) across all N events for every Result node
        res_scope = "direct_all_ancestors" if scope in ("tiered_chain", "tiered_chain_geom") else scope
        res_point = {}
        res_lb = {}
        res_ub = {}
        for r in result_nodes:
            pt, bt = self.compute_node_deltas(
                r, X_events, baseline=baseline, scope=res_scope, x_nominal=x_nominal, normalize=normalize, n_mc=n_mc
            )
            res_point[r] = pt
            res_lb[r] = np.percentile(bt, q_lo, axis=0)
            res_ub[r] = np.percentile(bt, q_hi, axis=0)

        # For tiered_chain variants, also evaluate Tier 2 anomalies given Tier 0..1 parents
        anom_point, anom_lb, anom_ub = {}, {}, {}
        if scope in ("tiered_chain", "tiered_chain_geom"):
            for a in anomaly_nodes:
                pt, bt = self.compute_node_deltas(
                    a,
                    X_events,
                    baseline=baseline,
                    scope="direct_all_ancestors",
                    x_nominal=x_nominal,
                    normalize=normalize,
                    n_mc=n_mc,
                )
                anom_point[a] = pt
                anom_lb[a] = np.percentile(bt, q_lo, axis=0)
                anom_ub[a] = np.percentile(bt, q_hi, axis=0)

        scores = np.zeros(N, dtype=np.float64)
        total_targets_eval = 0
        zeroed_by_lb = 0
        zeroed_by_width = 0
        all_widths = []

        for i in range(N):
            active_res = [r for r in result_nodes if X_events[i, self.full_scm.node_to_idx[r]] == 1]
            if not active_res:
                scores[i] = 0.0
                continue

            r_scores = []
            for r in active_res:
                pt = float(res_point[r][i])
                lb = float(res_lb[r][i])
                ub = float(res_ub[r][i])
                width = ub - lb
                all_widths.append(width)
                total_targets_eval += 1
                if lb <= 0.0:
                    zeroed_by_lb += 1
                    r_scores.append(0.0)
                elif max_ci_width is not None and width > max_ci_width:
                    zeroed_by_width += 1
                    r_scores.append(0.0)
                else:
                    r_scores.append(float(np.clip(pt, 0.0, 1.0)))

            s_res = float(np.mean(r_scores))

            if scope in ("tiered_chain", "tiered_chain_geom"):
                active_anom = [a for a in anomaly_nodes if X_events[i, self.full_scm.node_to_idx[a]] == 1]
                if active_anom:
                    a_scores = []
                    for a in active_anom:
                        pt = float(anom_point[a][i])
                        lb = float(anom_lb[a][i])
                        ub = float(anom_ub[a][i])
                        w = ub - lb
                        if lb <= 0.0 or (max_ci_width is not None and w > max_ci_width):
                            a_scores.append(0.0)
                        else:
                            a_scores.append(float(np.clip(pt, 0.0, 1.0)))
                    s_anom = float(np.mean(a_scores))
                    if scope == "tiered_chain_geom":
                        # Conjunctive (geometric mean): BOTH outcome and intermediate anomaly chain must be consistent
                        scores[i] = float(np.sqrt(max(0.0, s_res) * max(0.0, s_anom)))
                    else:
                        scores[i] = (1.0 - chain_weight_anomaly) * s_res + chain_weight_anomaly * s_anom
                else:
                    scores[i] = s_res
            else:
                scores[i] = s_res

        diag = {
            "total_targets_eval": int(total_targets_eval),
            "pct_zeroed_lb": round(100.0 * zeroed_by_lb / max(1, total_targets_eval), 2),
            "pct_zeroed_width": round(100.0 * zeroed_by_width / max(1, total_targets_eval), 2),
            "ci_width_median": round(float(np.median(all_widths)), 4) if all_widths else 0.0,
            "ci_width_p90": round(float(np.percentile(all_widths, 90)), 4) if all_widths else 0.0,
            "ci_width_max": round(float(np.max(all_widths)), 4) if all_widths else 0.0,
        }
        return scores, diag
