import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression

plt.rcParams.update(
    {
        "font.size": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
    }
)

os.chdir(os.path.dirname(__file__))

df = pd.read_csv("./monotonicity_results.csv")

df_grouped = df.groupby(by=["perc"]).mean()

x = np.array(df_grouped.index) * 100
y = np.array(df_grouped["score"])

idx = np.argsort(x)
x_sorted = x[idx]
y_sorted = y[idx]

iso_reg = IsotonicRegression(increasing=False)
y_iso = iso_reg.fit_transform(x_sorted, y_sorted)

plt.figure(figsize=(7, 5))

plt.scatter(x_sorted, y_sorted, color="#ed6a5a", label="Mean CCS")
plt.plot(x_sorted, y_iso, color="#36c9c6", linewidth=2, label="Isotonic Regression")


plt.xlabel("Alteration (%)")
plt.ylabel("CCS")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("monotonicity_plot.pdf", pad_inches=0, bbox_inches='tight')

plt.close()


percs = df["perc"].unique()
percs.sort()
w = 0.5

for k, perc in enumerate(percs):
    data = df[df["perc"] == perc]["score"]
    pos = k * (w + 0.1)
    plt.violinplot(data, positions=[pos], widths=w, showmedians=True, showextrema=False)
plt.xticks(ticks=np.arange(len(percs)) * (w + 0.1), labels=[f"{int(p*100)}%" for p in percs])
plt.xlabel("Alteration (%)")
plt.ylabel("CCS")
plt.grid(True)
plt.tight_layout()
plt.savefig("monotonicity_violin_plot.pdf", pad_inches=0, bbox_inches='tight')