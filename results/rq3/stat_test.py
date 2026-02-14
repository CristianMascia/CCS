from scipy.stats import ranksums
import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv("./comparison_ccs_comb.csv")

df_rand = df[df["source"] == "random"]
df_test = df[df["source"] == "test"]

print("CCS_comb")
print(ranksums(df_rand["CCS_comb"].values, df_test["CCS_comb"].values).pvalue)

df = pd.read_csv("./comparison_ccs_narrative.csv")

df_rand = df[df["source"] == "random"]
df_test = df[df["source"] == "test"]

print("CCS_narrative")
print(ranksums(df_rand["CCS_narrative"].values, df_test["CCS_narrative"].values).pvalue)
