import pandas as pd
import os
import matplotlib.pyplot as plt


plt.rcParams.update(
    {
        "font.size": 16,
        "axes.labelsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    }
)
os.chdir(os.path.dirname(__file__))

color_true = "#ed6a5a"
color_false = "#36c9c6"

df = pd.read_csv("./exp/experiments_results.csv")

df = df.groupby(["ALPHA", "isValid"])["SCORE"].agg(["mean", "min", "max"]).reset_index()

df_true = df[df["isValid"] == 1]
df_false = df[df["isValid"] == 0]

plt.figure(figsize=(7, 5))
plt.plot(
    df_true["ALPHA"],
    df_true["mean"],
    marker="o",
    color=color_true,
    label="Plausible",
)
plt.plot(df_false["ALPHA"], df_false["mean"], marker="o", color=color_false, label="Implausible")


for alpha in df_true["ALPHA"].unique():
    df_true_alpha = df_true[df_true["ALPHA"] == alpha]
    df_false_alpha = df_false[df_false["ALPHA"] == alpha]

    plt.vlines(alpha, df_true_alpha["min"].values[0], df_true_alpha["max"].values[0], color=color_true, linewidth=1)
    plt.vlines(alpha, df_false_alpha["min"].values[0], df_false_alpha["max"].values[0], color=color_false, linewidth=1)


plt.xlabel(r"Uncertainty [$\alpha$]")
plt.ylabel("CCS")
plt.legend()
plt.grid(False)
plt.xticks(df["ALPHA"].unique())
plt.tight_layout()
plt.savefig("./rq2_plot.pdf", pad_inches=0, bbox_inches="tight")
