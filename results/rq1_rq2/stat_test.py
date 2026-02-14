from scipy.stats import ranksums
import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv("./exp/experiments_results.csv")

df = df.groupby(['ALPHA', 'isValid', 'REP'])['SCORE'].mean().reset_index()

couples = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1)]

for a1, a2 in couples:
    df1 = df[df["ALPHA"] == a1]
    df2 = df[df["ALPHA"] == a2]

    true_score1 = df1[df1["isValid"] == 1]["SCORE"].values
    true_score2 = df2[df2["isValid"] == 1]["SCORE"].values

    print(f"Comparing ALPHA {a1} and ALPHA {a2}")
    print("True scores comparison:")
    print(ranksums(true_score1, true_score2).pvalue < 0.05)
