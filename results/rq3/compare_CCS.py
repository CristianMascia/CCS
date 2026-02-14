import pandas as pd
import os
import sys

sys.path.append("./code/")
from CCS import CausalConsistency

os.chdir(os.path.dirname(os.path.abspath(__file__)))

df_out = pd.DataFrame(columns=["source", "ID", "CCS_comb"])
df_out_narr = pd.DataFrame(columns=["source", "ID", "CCS_narrative"])

for source in ["random", "test"]:
    df_comb = pd.read_csv(f"./ccs_comb_{source}.csv")
    df_narr = pd.read_csv(f"./ccs_narr_{source}.csv")

    for id in df_comb["ID"].unique():
        sub_df = df_comb[df_comb["ID"] == id]
        aces = []
        for _, row in sub_df.iterrows():
            aces.append((row.Target, row.ACE, row.LowerBound, row.UpperBound))
        score_comb = CausalConsistency.calculate_score_comb_from_raw(aces)
        df_out.loc[len(df_out)] = [source, id, score_comb]

    for id in df_narr["ID"].unique():
        score = df_narr.loc[df_narr["ID"] == id]["score"].values[0]
        print(score)
        if pd.isna(score):
            continue
        df_out_narr.loc[len(df_out_narr)] = [source, id, score]
    
df_out.to_csv("./comparison_ccs_comb.csv", index=False)
df_out_narr.to_csv("./comparison_ccs_narrative.csv", index=False)

