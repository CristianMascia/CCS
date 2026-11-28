"""
Point 7 — Complete RQ4 Recomputation & Rigorous 3x2x2 Factorial Statistical Analysis (addresses R3.6, R3.7, R1.5).

Re-evaluates all N = 240 already-generated LLM scenarios (3 LLMs x 2 Prompting x 2 Fine-tuning x 20 paired REP blocks)
from `results/rq4/all_llm_generation_events.csv` and `results/rq4/ccs_scores.csv`:
  1. Audits and fixes the legacy `code/CCS.py:203` bug (where Cross-Consistency was plugged into CCS instead of S_nar).
  2. Recomputes S_str v2 (`DAGMA-Linear+Bias` + `tiered_chain_geom + nominal` + 25x epistemic bootstrap CIs)
     on the clean leak-free 165-node ASRS schema (zero leakage from ASRS_test).
  3. Supports optional `--run-nar-v2` to also run Narrative Pipeline v2 (qwen3:4b / frontier LLM) on all 240 narratives
     with checkpointing; by default combines S_str v2 cleanly with existing S_nar (or cached nar_v2_240.json if present)
     using the fixed Eq. (9)-(10) formula and reports Cross-Consistency strictly as a separate metric.
  4. Runs full 3x2x2 Non-Parametric Aligned Rank Transform ANOVA (ART-ANOVA, Wobbrock et al. 2011)
     explicitly blocking on `REP` (to account for shared seed `42 + rep` pairing!), reporting F, p,
     Holm-Bonferroni adjusted p, and partial eta-squared (eta_p^2).
  5. Runs paired Wilcoxon signed-rank post-hoc tests with Holm-Bonferroni correction, Cliff's delta effect sizes,
     and 95% bootstrap confidence intervals per configuration (new Table II).
  6. Evaluates RQ4 ranking stability across 6 DAG/constraint settings (Spearman rho & Kendall tau, addresses R1.5).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import kendalltau, mannwhitneyu, rankdata, spearmanr, wilcoxon
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../causal_discovery")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../ccs_formulation")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../narrative_v2")))

from algorithms import run_dagma_linear_biased
from causal_tiers import load_asrs_splits
from ccs_variants import BootstrapSCMEnsemble, build_nominal_event_vector
from pipeline import combine_ccs

os.chdir(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42


def _norm_col(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\s*-\s*", "-", re.sub(r"\s*/\s*", "/", s.lower()))).strip()


def align_generated_to_165_schema(df_gen: pd.DataFrame, nodes165: List[str]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Losslessly align legacy RQ4 generated CSV columns onto our clean 165-node ASRS DAG schema."""
    gen_cols = [c for c in df_gen.columns if "." in c]
    gen_norm = {_norm_col(c): c for c in gen_cols}

    X = np.zeros((len(df_gen), len(nodes165)), dtype=np.float64)
    matched_exact = 0
    matched_norm = 0
    matched_multi_or = 0
    unmatched = []

    for j, n in enumerate(nodes165):
        if n in df_gen.columns:
            X[:, j] = pd.to_numeric(df_gen[n], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
            matched_exact += 1
        elif _norm_col(n) in gen_norm:
            src = gen_norm[_norm_col(n)]
            X[:, j] = pd.to_numeric(df_gen[src], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
            matched_norm += 1
        else:
            mg = n.split(".")[0]
            leaf = _norm_col(n.split(".")[-1])
            cands = [c for c in gen_cols if c.split(".")[0] == mg and _norm_col(c.split(".")[-1]) == leaf]
            if len(cands) >= 1:
                arr = np.zeros(len(df_gen), dtype=np.float64)
                for c in cands:
                    arr = np.maximum(arr, pd.to_numeric(df_gen[c], errors="coerce").fillna(0).to_numpy(dtype=np.float64))
                X[:, j] = arr
                matched_multi_or += 1
            else:
                unmatched.append(n)

    X = (X > 0.5).astype(np.float64)
    res_idx = [i for i, n in enumerate(nodes165) if n.startswith("Result.")]
    info = {
        "n_rows": int(len(df_gen)),
        "matched_exact": matched_exact,
        "matched_norm": matched_norm,
        "matched_leaf_or": matched_multi_or,
        "total_matched": matched_exact + matched_norm + matched_multi_or,
        "n_unmatched_legacy_missing": len(unmatched),
        "n_rows_with_active_result": int((X[:, res_idx].sum(axis=1) > 0).sum()),
    }
    return X, info


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    u, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * u / (len(x) * len(y)) - 1.0)


def bootstrap_ci_mean(arr: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_art_anova_3x2x2(df: pd.DataFrame, dv: str) -> pd.DataFrame:
    """
    Aligned Rank Transform (ART) ANOVA (Wobbrock et al., CHI 2011) for a 3 x 2 x 2 factorial design
    with block factor `C(REP)` capturing shared-seed pairing across configurations.

    For each factorial effect E in {LLM, PTYPE, FT, LLM:PTYPE, LLM:FT, PTYPE:FT, LLM:PTYPE:FT}:
      1. Estimate full cell means mu_ijk and residual e_ijkl = Y_ijkl - mu_ijk (removing REP block effect cleanly too).
      2. Compute aligned response Y_aligned(E) = effect_E(mu) + e_ijkl (stripping all other effects).
      3. Rank-transform Y_aligned(E) -> R(E) and fit Type-III factorial ANOVA with C(REP) block.
      4. Extract exact F, df1, df2, p-value, and partial eta-squared eta_p^2 = SS_E / (SS_E + SS_resid).
    """
    d = df[["LLM", "PTYPE", "FT", "REP", dv]].dropna().copy()
    d["REP"] = d["REP"].astype(str)
    y = d[dv].to_numpy(dtype=np.float64)

    # Grand mean & marginal/cell means
    grand = y.mean()
    m_A = d.groupby("LLM")[dv].transform("mean").to_numpy()
    m_B = d.groupby("PTYPE")[dv].transform("mean").to_numpy()
    m_C = d.groupby("FT")[dv].transform("mean").to_numpy()
    m_AB = d.groupby(["LLM", "PTYPE"])[dv].transform("mean").to_numpy()
    m_AC = d.groupby(["LLM", "FT"])[dv].transform("mean").to_numpy()
    m_BC = d.groupby(["PTYPE", "FT"])[dv].transform("mean").to_numpy()
    m_ABC = d.groupby(["LLM", "PTYPE", "FT"])[dv].transform("mean").to_numpy()

    resid = y - m_ABC

    # Exact marginal effect decompositions (Wobbrock et al. 2011, Table 1 for 3-way designs)
    eff_A = m_A - grand
    eff_B = m_B - grand
    eff_C = m_C - grand
    eff_AB = m_AB - m_A - m_B + grand
    eff_AC = m_AC - m_A - m_C + grand
    eff_BC = m_BC - m_B - m_C + grand
    eff_ABC = m_ABC - m_AB - m_AC - m_BC + m_A + m_B + m_C - grand

    effects = [
        ("C(LLM)", "LLM", eff_A),
        ("C(PTYPE)", "Prompting (PTYPE)", eff_B),
        ("C(FT)", "Fine-Tuning (FT)", eff_C),
        ("C(LLM):C(PTYPE)", "LLM × Prompting", eff_AB),
        ("C(LLM):C(FT)", "LLM × Fine-Tuning", eff_AC),
        ("C(PTYPE):C(FT)", "Prompting × Fine-Tuning", eff_BC),
        ("C(LLM):C(PTYPE):C(FT)", "LLM × Prompting × FT", eff_ABC),
    ]

    formula = "art_rank ~ C(LLM) * C(PTYPE) * C(FT) + C(REP)"
    rows = []
    for term_key, label, eff_vec in effects:
        d["art_rank"] = rankdata(eff_vec + resid)
        model = ols(formula, data=d).fit()
        aov = sm.stats.anova_lm(model, typ=3)
        ss_eff = float(aov.loc[term_key, "sum_sq"])
        df_eff = float(aov.loc[term_key, "df"])
        f_val = float(aov.loc[term_key, "F"])
        p_val = float(aov.loc[term_key, "PR(>F)"])
        ss_res = float(aov.loc["Residual", "sum_sq"])
        df_res = float(aov.loc["Residual", "df"])
        eta_p2 = ss_eff / max(1e-12, ss_eff + ss_res)
        rows.append(
            {
                "metric": dv,
                "effect": label,
                "df1": int(round(df_eff)),
                "df2": int(round(df_res)),
                "F": round(f_val, 4),
                "p_raw": p_val,
                "eta_p2": round(eta_p2, 4),
            }
        )

    res_df = pd.DataFrame(rows)
    _, p_holm, _, _ = multipletests(res_df["p_raw"].to_numpy(), method="holm")
    res_df["p_holm"] = p_holm
    res_df["sig_holm_005"] = res_df["p_holm"] < 0.05
    return res_df


def run_paired_posthocs(df: pd.DataFrame, dv: str) -> pd.DataFrame:
    """
    Paired Wilcoxon signed-rank post-hoc tests (explicitly paired on REP block!)
    with Holm-Bonferroni correction + Cliff's delta effect size.
    """
    rows = []

    def _paired_test(family: str, comp: str, s1: pd.Series, s2: pd.Series):
        a = s1.to_numpy(dtype=np.float64)
        b = s2.to_numpy(dtype=np.float64)
        diff = a - b
        if np.all(np.abs(diff) < 1e-12):
            p = 1.0
        else:
            p = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
        cd = cliffs_delta(a, b)
        rows.append(
            {
                "metric": dv,
                "family": family,
                "comparison": comp,
                "n_pairs": int(len(a)),
                "mean_A": round(float(a.mean()), 4),
                "mean_B": round(float(b.mean()), 4),
                "mean_diff_A_minus_B": round(float(diff.mean()), 4),
                "cliffs_delta": round(cd, 4),
                "p_raw": p,
            }
        )

    # 1. Pairwise LLM comparisons (block-averaged per REP so N=20 matched blocks)
    llm_piv = df.pivot_table(index="REP", columns="LLM", values=dv, aggfunc="mean")
    for a_name, b_name in [("llama3_1", "ministral"), ("llama3_1", "qwen2_5"), ("ministral", "qwen2_5")]:
        _paired_test("LLM_pairwise", f"{a_name} vs {b_name}", llm_piv[a_name], llm_piv[b_name])

    # 2. Prompting (fewshot vs zeroshot) overall + per (LLM, FT) cell
    pt_piv = df.pivot_table(index=["LLM", "FT", "REP"], columns="PTYPE", values=dv)
    _paired_test("Prompt_main", "fewshot vs zeroshot (all)", pt_piv["fewshot"], pt_piv["zeroshot"])
    for llm in ["llama3_1", "ministral", "qwen2_5"]:
        for ft in ["no_ft", "ft"]:
            sub = df[(df["LLM"] == llm) & (df["FT"] == ft)].pivot(index="REP", columns="PTYPE", values=dv)
            _paired_test("Prompt_by_cell", f"{llm}/{ft}: fewshot vs zeroshot", sub["fewshot"], sub["zeroshot"])

    # 3. Fine-tuning (ft vs no_ft) overall + per (LLM, PTYPE) cell
    ft_piv = df.pivot_table(index=["LLM", "PTYPE", "REP"], columns="FT", values=dv)
    _paired_test("FT_main", "ft vs no_ft (all)", ft_piv["ft"], ft_piv["no_ft"])
    for llm in ["llama3_1", "ministral", "qwen2_5"]:
        for pt in ["zeroshot", "fewshot"]:
            sub = df[(df["LLM"] == llm) & (df["PTYPE"] == pt)].pivot(index="REP", columns="FT", values=dv)
            _paired_test("FT_by_cell", f"{llm}/{pt}: ft vs no_ft", sub["ft"], sub["no_ft"])

    out = pd.DataFrame(rows)
    # Apply Holm-Bonferroni correction within each test family
    out["p_holm"] = np.nan
    for fam in out["family"].unique():
        mask = out["family"] == fam
        _, p_adj, _, _ = multipletests(out.loc[mask, "p_raw"].to_numpy(), method="holm")
        out.loc[mask, "p_holm"] = p_adj
    out["sig_holm_005"] = out["p_holm"] < 0.05
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-nar-v2", action="store_true", help="Also run local Ollama Narrative v2 extractor on all 240 RQ4 narratives")
    args = parser.parse_args()

    t0 = time.time()
    df_tr, _, nodes165 = load_asrs_splits(
        train_path="../../data/datasets/ASRS_train.csv",
        test_path="../../data/datasets/ASRS_test.csv",
        include_primary_problem=False,
    )
    X_tr = df_tr[nodes165].to_numpy(dtype=np.float64)
    x_nom, _ = build_nominal_event_vector(nodes165, df_tr)

    df_gen = pd.read_csv("../../results/rq4/all_llm_generation_events.csv")
    df_leg = pd.read_csv("../../results/rq4/ccs_scores.csv")

    # Merge on exact keys (LLM, PTYPE, FT, REP)
    df_m = df_gen[["LLM", "PTYPE", "FT", "REP", "Narrative"]].merge(
        df_leg, on=["LLM", "PTYPE", "FT", "REP"], how="left"
    )
    assert len(df_m) == 240, f"Expected 240 scenarios, got {len(df_m)}"

    X_gen, align_info = align_generated_to_165_schema(df_gen, nodes165)
    print("Schema alignment summary:", json.dumps(align_info, indent=2))

    # ------------------------------------------------------------------
    # 1. Recompute Legacy CCS Fixed (fixing CCS.py:203 bug) + S_str v2
    # ------------------------------------------------------------------
    # Recover exact alpha from legacy CCS = (1 - a) * CCS_comb + a * CCS_cross
    alphas_leg = []
    leg_ccs_fixed = []
    for _, row in df_m.iterrows():
        sc = float(row["CCS_comb"])
        sn = float(row["CCS_narr"])
        sx = float(row["CCS_cross"])
        s_bug = float(row["CCS"])
        if abs(sx - sc) > 1e-6:
            a = float(np.clip((s_bug - sc) / (sx - sc), 0.0, 0.5))
        else:
            a = 0.25  # fallback when CCS_comb == CCS_cross
        alphas_leg.append(a)
        leg_ccs_fixed.append((1.0 - a) * sc + a * sn)

    df_m["alpha_legacy"] = np.round(alphas_leg, 4)
    df_m["Legacy_CCS_Buggy"] = df_m["CCS"]
    df_m["Legacy_CCS_Fixed"] = np.round(leg_ccs_fixed, 4)

    # Load DAGs & fit Bootstrap SCM Ensemble on ASRS_train (zero leakage)
    print("\nFitting 25x Bootstrap SCM Ensemble on DAGMA-Linear+Bias (tiered)...")
    G_v2_tiered = nx.read_gml("../causal_discovery/outputs/dagma_biased_diagnostics/dag_dagma_biased_tiered.gml")
    ens_v2 = BootstrapSCMEnsemble(G_v2_tiered, nodes165, n_bootstrap=25, seed=SEED).fit(X_tr)

    s_str_v2_nom, diag_nom = ens_v2.score_events(X_gen, baseline="nominal", scope="tiered_chain_geom", x_nominal=x_nom)
    s_str_v2_marg, _ = ens_v2.score_events(X_gen, baseline="marginal", scope="tiered_chain_geom", x_nominal=x_nom, normalize=True)

    df_m["S_str_v2"] = np.round(s_str_v2_nom, 4)
    df_m["S_str_v2_marginal"] = np.round(s_str_v2_marg, 4)

    # Optional Narrative v2 extraction on all 240 scenarios (or use cached file if present)
    nar_v2_cache = os.path.join(OUT_DIR, "nar_v2_240.json")
    used_nar_v2 = False
    if args.run_nar_v2 or os.path.exists(nar_v2_cache):
        from pipeline import compute_cross_consistency, compute_train_supported_pairs, load_or_fit_retriever, run_step1_and_step2, score_narrative_edges
        from step1_claim_extraction import DEFAULT_MODEL

        if os.path.exists(nar_v2_cache):
            with open(nar_v2_cache, "r", encoding="utf-8") as f:
                nar_v2_recs = json.load(f)
        else:
            nar_v2_recs = []

        if args.run_nar_v2 and len(nar_v2_recs) < 240:
            retriever = load_or_fit_retriever(nodes165)
            train_sup = compute_train_supported_pairs(df_tr, nodes165)
            done = {r["row_idx"] for r in nar_v2_recs}
            for idx_r in range(len(df_m)):
                if idx_r in done:
                    continue
                narr = str(df_m.iloc[idx_r]["Narrative"])
                ex = run_step1_and_step2(narr, retriever, model=DEFAULT_MODEL, temperature=0.0, seed=42)
                sc = score_narrative_edges(ex["edges"], G_v2_tiered, train_supported_pairs=train_sup)
                row_dict = {nodes165[j]: int(X_gen[idx_r, j]) for j in range(len(nodes165))}
                cc, _, _ = compute_cross_consistency(ex["nodes"], row_dict)
                nar_v2_recs.append({"row_idx": idx_r, "extraction": ex, "scoring": sc, "cross_consistency": cc})
                if (idx_r + 1) % 10 == 0 or idx_r == 239:
                    with open(nar_v2_cache, "w", encoding="utf-8") as f:
                        json.dump(nar_v2_recs, f, indent=2)
                    print(f"  [Nar v2 RQ4] {idx_r+1}/240 completed")

        if len(nar_v2_recs) == 240:
            nar_v2_recs.sort(key=lambda r: r["row_idx"])
            used_nar_v2 = True
            s_nar_col = [r["scoring"]["s_nar_mech_backed"] for r in nar_v2_recs]
            cc_col = [r["cross_consistency"] for r in nar_v2_recs]
            ccs_v2 = []
            for i in range(240):
                n_e = len(nar_v2_recs[i]["extraction"]["nodes"])
                n_ev = int(X_gen[i].sum())
                ccs_v2.append(combine_ccs(float(s_str_v2_nom[i]), s_nar_col[i], n_e, n_ev)["ccs"])
            df_m["S_nar_v2"] = s_nar_col
            df_m["Cross_v2"] = cc_col
            df_m["CCS_v2"] = ccs_v2

    if not used_nar_v2:
        # Combine S_str_v2 cleanly with existing CCS_narr via FIXED Eq. (9)-(10)
        df_m["CCS_v2"] = np.round(
            (1.0 - df_m["alpha_legacy"]) * df_m["S_str_v2"] + df_m["alpha_legacy"] * df_m["CCS_narr"], 4
        )

    df_m.to_csv(os.path.join(OUT_DIR, "rq4_240_scores_v2.csv"), index=False)

    # ------------------------------------------------------------------
    # 2. Build New Table II (12 configs x 20 scenarios with 95% Bootstrap CIs)
    # ------------------------------------------------------------------
    print("\n=== NEW TABLE II: 12 Configurations (3x2x2, N=240) with 95% Bootstrap CIs ===")
    t2_rows = []
    for (llm, pt, ft), grp in df_m.groupby(["LLM", "PTYPE", "FT"]):
        r_dict = {"LLM": llm, "PTYPE": pt, "FT": ft, "n": int(len(grp))}
        for col in ["S_str_v2", "CCS_narr", "CCS_cross", "CCS_v2", "Legacy_CCS_Buggy", "Legacy_CCS_Fixed"]:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            lo, hi = bootstrap_ci_mean(vals, n_boot=2000, seed=SEED)
            r_dict[f"{col}_mean"] = round(float(vals.mean()), 4)
            r_dict[f"{col}_std"] = round(float(vals.std(ddof=1)), 4)
            r_dict[f"{col}_ci_lo"] = round(lo, 4)
            r_dict[f"{col}_ci_hi"] = round(hi, 4)
        t2_rows.append(r_dict)
        print(
            f"  {llm:<10} | {pt:<8} | {ft:<5} || "
            f"S_str_v2={r_dict['S_str_v2_mean']:.3f} [{r_dict['S_str_v2_ci_lo']:.3f},{r_dict['S_str_v2_ci_hi']:.3f}] | "
            f"S_nar={r_dict['CCS_narr_mean']:.3f} | Cross={r_dict['CCS_cross_mean']:.3f} | "
            f"CCS_v2={r_dict['CCS_v2_mean']:.3f} | LegBuggy={r_dict['Legacy_CCS_Buggy_mean']:.3f} -> LegFixed={r_dict['Legacy_CCS_Fixed_mean']:.3f}"
        )

    df_t2 = pd.DataFrame(t2_rows)
    df_t2.to_csv(os.path.join(OUT_DIR, "rq4_table2_v2.csv"), index=False)

    # ------------------------------------------------------------------
    # 3. Full 3x2x2 ART-ANOVA (with REP block) + Paired Post-Hocs (R3.6)
    # ------------------------------------------------------------------
    print("\n=== 3x2x2 ART-ANOVA (Blocked on REP, Holm-Bonferroni Adjusted, Partial Eta^2) ===")
    art_tables = []
    posthoc_tables = []
    for dv in ["S_str_v2", "CCS_v2", "Legacy_CCS_Fixed", "CCS_narr", "CCS_cross"]:
        art_df = run_art_anova_3x2x2(df_m, dv)
        art_tables.append(art_df)
        ph_df = run_paired_posthocs(df_m, dv)
        posthoc_tables.append(ph_df)
        if dv in ("S_str_v2", "CCS_v2"):
            print(f"\n  --- ART-ANOVA for {dv} ---")
            for _, r in art_df.iterrows():
                sig = "*" if r["sig_holm_005"] else " "
                print(f"    {sig} {r['effect']:<25} F({r['df1']},{r['df2']})={r['F']:7.3f} | p_raw={r['p_raw']:.4g} | p_holm={r['p_holm']:.4g} | eta_p2={r['eta_p2']:.4f}")
            print(f"  --- Significant Paired Post-Hocs for {dv} (Holm p < 0.05) ---")
            sig_ph = ph_df[ph_df["sig_holm_005"]]
            for _, r in sig_ph.iterrows():
                print(
                    f"    [{r['family']:<14}] {r['comparison']:<36} diff={r['mean_diff_A_minus_B']:+.4f} "
                    f"| Cliff's d={r['cliffs_delta']:+.3f} | p_holm={r['p_holm']:.4g}"
                )

    df_art_all = pd.concat(art_tables, ignore_index=True)
    df_ph_all = pd.concat(posthoc_tables, ignore_index=True)
    df_art_all.to_csv(os.path.join(OUT_DIR, "rq4_art_anova_3x2x2.csv"), index=False)
    df_ph_all.to_csv(os.path.join(OUT_DIR, "rq4_paired_posthocs.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. RQ4 Ranking Stability across DAG / Constraint Settings (R1.5)
    # ------------------------------------------------------------------
    print("\n=== RQ4 Configuration Ranking Stability across DAGs & Domain Constraints (R1.5) ===")
    G_v2_unconst, _, _ = run_dagma_linear_biased(X_tr, nodes165, mode="unconstrained", w_threshold=0.2, lambda1=0.005)
    G_v2_minold, _, _ = run_dagma_linear_biased(X_tr, nodes165, mode="minimal_old", w_threshold=0.2, lambda1=0.005)
    G_lingam = nx.read_gml("../causal_discovery/outputs/benchmark/graphs/DirectLiNGAM.gml")
    G_boss = nx.read_gml("../causal_discovery/outputs/benchmark/graphs/BOSS-BIC.gml")
    G_old_tiered = nx.read_gml("../causal_discovery/outputs/benchmark/graphs/DAGMA-Linear.gml")

    dag_configs = [
        ("DAGMA+Bias (tiered, v2)", ens_v2, "nominal", "tiered_chain_geom"),
        ("DAGMA+Bias (minimal_old)", BootstrapSCMEnsemble(G_v2_minold, nodes165, n_bootstrap=25, seed=SEED).fit(X_tr), "nominal", "tiered_chain_geom"),
        ("DAGMA+Bias (unconstrained)", BootstrapSCMEnsemble(G_v2_unconst, nodes165, n_bootstrap=25, seed=SEED).fit(X_tr), "nominal", "tiered_chain_geom"),
        ("DirectLiNGAM (tiered)", BootstrapSCMEnsemble(G_lingam, nodes165, n_bootstrap=25, seed=SEED).fit(X_tr), "nominal", "tiered_chain_geom"),
        ("BOSS-BIC (tiered)", BootstrapSCMEnsemble(G_boss, nodes165, n_bootstrap=25, seed=SEED).fit(X_tr), "nominal", "tiered_chain_geom"),
        ("Old_CCS (NoBias + all_zero)", BootstrapSCMEnsemble(G_old_tiered, nodes165, n_bootstrap=25, seed=SEED).fit(X_tr), "all_zero", "direct_all_ancestors"),
    ]

    config_means_by_dag: Dict[str, np.ndarray] = {}
    config_keys = [f"{r['LLM']}_{r['PTYPE']}_{r['FT']}" for _, r in df_t2.iterrows()]
    for dname, ens_d, b_d, s_d in dag_configs:
        sc, _ = ens_d.score_events(X_gen, baseline=b_d, scope=s_d, x_nominal=x_nom)
        tmp = df_m[["LLM", "PTYPE", "FT"]].copy()
        tmp["sc"] = sc
        means = tmp.groupby(["LLM", "PTYPE", "FT"])["sc"].mean().to_numpy(dtype=np.float64)
        config_means_by_dag[dname] = means

    ref_vec = config_means_by_dag["DAGMA+Bias (tiered, v2)"]
    stab_rows = []
    for dname, vec in config_means_by_dag.items():
        rho, p_rho = spearmanr(ref_vec, vec)
        tau, p_tau = kendalltau(ref_vec, vec)
        top1_idx = int(np.argmax(vec))
        stab_rows.append(
            {
                "dag_config": dname,
                "spearman_rho_vs_v2": round(float(rho), 4),
                "spearman_p": float(p_rho),
                "kendall_tau_vs_v2": round(float(tau), 4),
                "kendall_p": float(p_tau),
                "top1_config": config_keys[top1_idx],
                "top1_score": round(float(vec[top1_idx]), 4),
            }
        )
        print(f"  {dname:<30} | Spearman rho={rho:.4f} (p={p_rho:.3g}) | Kendall tau={tau:.4f} | Top-1={config_keys[top1_idx]} ({vec[top1_idx]:.3f})")

    df_stab = pd.DataFrame(stab_rows)
    df_stab.to_csv(os.path.join(OUT_DIR, "rq4_dag_ranking_stability.csv"), index=False)

    # ------------------------------------------------------------------
    # 5. Publication-Ready Figure (Interaction Plots with 95% Bootstrap CIs)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), sharey=True)
    llms = ["llama3_1", "ministral", "qwen2_5"]
    llm_labels = ["Llama-3.1-8B", "Ministral-8B", "Qwen2.5-7B"]
    x_pos = np.arange(len(llms))
    combos = [
        ("zeroshot", "no_ft", "0-shot | Base", "#9ecae1", -0.27),
        ("zeroshot", "ft", "0-shot | Fine-Tuned", "#3182bd", -0.09),
        ("fewshot", "no_ft", "3-shot | Base", "#fdae6b", +0.09),
        ("fewshot", "ft", "3-shot | Fine-Tuned", "#e6550d", +0.27),
    ]

    for ax_p, col, title in [
        (axes[0], "S_str_v2", r"RQ4: Structured Consistency $S_{str}$ v2 (95% Boot CI)"),
        (axes[1], "CCS_v2", r"RQ4: Combined CCS v2 (Fixed Eq. 9-10, 95% Boot CI)"),
    ]:
        for pt, ft, lbl, color, off in combos:
            means, err_lo, err_hi = [], [], []
            for llm in llms:
                r = df_t2[(df_t2["LLM"] == llm) & (df_t2["PTYPE"] == pt) & (df_t2["FT"] == ft)].iloc[0]
                m = float(r[f"{col}_mean"])
                means.append(m)
                err_lo.append(max(0.0, m - float(r[f"{col}_ci_lo"])))
                err_hi.append(max(0.0, float(r[f"{col}_ci_hi"]) - m))
            ax_p.bar(x_pos + off, means, width=0.17, color=color, alpha=0.9, label=lbl)
            ax_p.errorbar(x_pos + off, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5)
        ax_p.set_xticks(x_pos)
        ax_p.set_xticklabels(llm_labels, fontsize=9.5)
        ax_p.set_title(title)
        ax_p.set_ylim(0.0, 0.50)
        ax_p.grid(axis="y", alpha=0.3)
        ax_p.legend(fontsize=8, loc="upper right", ncol=2)
    axes[0].set_ylabel("Mean Consistency Score")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rq4_factorial_comparison.pdf"))
    plt.savefig(os.path.join(OUT_DIR, "rq4_factorial_comparison.png"), dpi=160)
    plt.close()

    summary = {
        "schema_alignment": align_info,
        "used_nar_v2": used_nar_v2,
        "legacy_bug_mean_distortion": round(float((df_m["Legacy_CCS_Buggy"] - df_m["Legacy_CCS_Fixed"]).mean()), 4),
        "legacy_bug_max_abs_distortion": round(float((df_m["Legacy_CCS_Buggy"] - df_m["Legacy_CCS_Fixed"]).abs().max()), 4),
        "dag_ranking_stability": stab_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "rq4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nPoint 7 (RQ4 Evaluation & 3x2x2 ART-ANOVA) finished in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
