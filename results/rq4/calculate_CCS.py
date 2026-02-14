import pandas as pd
import os
import sys

sys.path.append("./code")
import pandas as pd
import os
import pickle
from CCS import CausalConsistency as CC
import pickle

os.chdir(os.path.dirname(os.path.abspath(__file__)))

df_comb = pd.read_csv("./ccs_comb_llm_gen.csv")
df_events = pd.read_csv("./all_llm_generation_events.csv")

df_out = pd.DataFrame(columns=["LLM", "PTYPE", "FT", "REP", "CCS_comb", "CCS_narr", "CCS_cross", "CCS"])

with open("./../../data/causal_model/cm.pkl", "rb") as f:
    cm = pickle.load(f)
for llm in df_comb["LLM"].unique():
    for ptype in df_comb["PTYPE"].unique():
        for ft in df_comb["FT"].unique():
            for rep in df_comb["REP"].unique():
                df_subset = df_comb[
                    (df_comb["LLM"] == llm)
                    & (df_comb["PTYPE"] == ptype)
                    & (df_comb["FT"] == ft)
                    & (df_comb["REP"] == rep)
                ]
                
                
                event = df_events[
                    (df_events["LLM"] == llm)
                    & (df_events["PTYPE"] == ptype)
                    & (df_events["FT"] == ft)
                    & (df_events["REP"] == rep)
                ]

                event = event.drop(columns=["LLM", "PTYPE", "FT", "REP", "Narrative"]).iloc[0].to_dict()

                
                aces = [
                    (target, ace, low, high)
                    for target, ace, low, high in zip(
                        df_subset["Target"], df_subset["ACE"], df_subset["LowerBound"], df_subset["UpperBound"]
                    )
                ]

                ccs_comb = CC.calculate_score_comb_from_raw(aces)

                path_cg = f"./cg_narratives/{llm}_{ft}_{ptype}_{rep}.pkl"
                if os.path.exists(path_cg):
                    with open(path_cg, "rb") as f:
                        cg_narrative = pickle.load(f)
                        ccs_narr, _, _, _, _ =CC.calculate_raw_for_narrative(cm, cg_narrative=cg_narrative)
                        ccs_cross, _, _ = CC.calculate_raw_cross_causal_consistency(cm, event, cg_narrative=cg_narrative)
                else:
                    ccs_narr = -1
                    ccs_cross = -1


                score = CC.calculate_score_from_raw(event, aces, cg_narrative=cg_narrative, cm=cm)



                df_out.loc[len(df_out)] = {"LLM": llm, "PTYPE": ptype, "FT": ft, "REP": rep, "CCS_comb": ccs_comb, "CCS_narr": ccs_narr, "CCS_cross": ccs_cross, "CCS": score}
                
df_out.to_csv("./ccs_scores_avg.csv", index=False)
stats = (
    df_out.groupby(["LLM", "PTYPE", "FT"])[["CCS_comb", "CCS_narr", "CCS_cross", "CCS"]]
    .agg(["mean", "std"])
)
stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
stats = stats.round(3)

stats.drop(columns=[ f"{col}_{f}" for col in ["CCS_comb", "CCS_narr", "CCS_cross"] for f in ["std", 'mean']], inplace=True)  # Drop std columns for narrative and cross-causal consistency

stats.reset_index().to_csv("./ccs_scores_avg.csv", index=False)
