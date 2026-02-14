import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 18,
        "axes.labelsize": 18,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
    }
)

df = pd.read_csv("./comparison_ccs_comb.csv")

colors = ["#ed6a5a", "#36c9c6"]
plt.figure(figsize=(5, 4))

w = 0.3
s = 0.2
poss = [0, w + s]

plt.boxplot(
    df[df["source"] == "random"]["CCS_comb"],
    positions=[poss[0]],
    widths=w,
    patch_artist=True,
    showcaps=False,
    boxprops=dict(facecolor=colors[0], color="black", linewidth=1.2),
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(color="black", linewidth=1.2),
    flierprops=dict(marker="o", color="black", alpha=1),
)


plt.boxplot(
    df[df["source"] == "test"]["CCS_comb"],
    positions=[poss[1]],
    widths=w,
    patch_artist=True,
    showcaps=False,
    boxprops=dict(facecolor=colors[1], color="black", linewidth=1.2),
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(color="black", linewidth=1.2),
    flierprops=dict(marker="o", color="black", alpha=1),
)
plt.xticks(ticks=poss, labels=["Random", "Test"])

plt.ylim(0, 1)
plt.ylabel("CCS")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.gca().set_facecolor("#F9F9F9")
plt.xlim(poss[0] - w, poss[1] + w)

plt.tight_layout()
plt.savefig("./rq3_comb.pdf", pad_inches=0, bbox_inches='tight')



















import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt




df = pd.read_csv("./comparison_ccs_narrative.csv")


print(df[df["source"] == "test"]["CCS_narrative"])


colors = ["#ed6a5a", "#36c9c6"]
plt.figure(figsize=(5, 4))

w = 0.3
s = 0.2
poss = [0, w + s]

plt.boxplot(
    df[df["source"] == "random"]["CCS_narrative"],
    positions=[poss[0]],
    widths=w,
    patch_artist=True,
    showcaps=False,
    boxprops=dict(facecolor=colors[0], color="black", linewidth=1.2),
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(color="black", linewidth=1.2),
    flierprops=dict(marker="o", color="black", alpha=1),
)


plt.boxplot(
    df[df["source"] == "test"]["CCS_narrative"],
    positions=[poss[1]],
    widths=w,
    patch_artist=True,
    showcaps=False,
    boxprops=dict(facecolor=colors[1], color="black", linewidth=1.2),
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(color="black", linewidth=1.2),
    flierprops=dict(marker="o", color="black", alpha=1),
)
plt.xticks(ticks=poss, labels=["Random", "Test"])

plt.ylabel("CCS")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.gca().set_facecolor("#F9F9F9")
plt.xlim(poss[0] - w, poss[1] + w)

plt.tight_layout()
plt.savefig("./rq3_narr.pdf", pad_inches=0, bbox_inches='tight')
