import pandas as pd
import matplotlib.pyplot as plt
import os

plt.rcParams.update(
    {
        "font.size": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
    }
)

os.chdir(os.path.dirname(__file__))

data = pd.read_csv("./exp/experiments_results.csv")
data = data[data["ALPHA"] == 0.0].reset_index(drop=True)

data_grouped = data.groupby("isValid")[["SCORE"]].mean().reset_index()

fig, ax = plt.subplots(figsize=(10, 5))


ax.bar(
    x=data_grouped["isValid"].astype(str),
    height=data_grouped["SCORE"],
    color=["#36c9c6", "#ed6a5a"],
)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Implausible", "Plausible"])
ax.set_ylabel("CCS")
ax.tick_params(axis="y")
plt.tight_layout()
plt.savefig("./rq1_barplot.pdf", pad_inches=0, bbox_inches="tight")
