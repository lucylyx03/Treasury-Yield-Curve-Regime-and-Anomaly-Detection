"""Draw the README figures from the notebook outputs (numbers copied from the notebook).

    python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
GREEN, RED, BLUE, ORANGE, GREY = "#2e9d5b", "#d64545", "#2f6fb5", "#e8762c", "#9aa3ad"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
MAT = ["1M", "3M", "6M", "1Y", "2Y", "5Y", "10Y", "20Y", "30Y"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1) the nine yield series (levels), read from data/
codes = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS5", "DGS10", "DGS20", "DGS30"]
frames = []
for c in codes:
    d = pd.read_csv(ROOT / "data" / f"{c}.csv")
    d.columns = ["Date", c]
    d["Date"] = pd.to_datetime(d["Date"])
    d[c] = pd.to_numeric(d[c], errors="coerce")
    frames.append(d.set_index("Date"))
y = pd.concat(frames, axis=1).sort_index()
fig, ax = plt.subplots(figsize=(10, 4))
cmap = plt.get_cmap("viridis")
for i, (c, m) in enumerate(zip(codes, MAT)):
    ax.plot(y.index, y[c], lw=1.1, color=cmap(i / 8), label=m)
ax.axvline(pd.Timestamp("2020-01-01"), color="black", ls="--", lw=1)
ax.text(pd.Timestamp("2020-02-01"), y.max().max() * 0.96, "test period starts", fontsize=9)
ax.set_ylabel("Yield (%)")
ax.legend(ncol=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=9)
ax.set_title("U.S. Treasury constant-maturity yields, 2010 to 2024", fontweight="bold", loc="left", pad=28)
save(fig, "yields.png")

# 2) scree plot of the training correlation matrix
eig = [4.75595773, 1.7350862, 0.91124804, 0.67912562, 0.44214025, 0.33357457, 0.10726428, 0.0219653, 0.01363801]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(range(1, 10), eig, marker="o", color=BLUE, lw=2)
ax.axhline(1, color=RED, ls="--", lw=1.2)
ax.text(9, 1.08, "Kaiser line (eigenvalue = 1)", color=RED, ha="right", fontsize=9)
ax.set_xlabel("Factor number")
ax.set_ylabel("Eigenvalue")
ax.set_title("Scree plot: two factors pass Kaiser, three are kept", fontweight="bold", loc="left")
save(fig, "scree.png")

# 3) factor loadings (varimax)
load = pd.DataFrame([[0.009840, 0.309245, -0.007502], [0.032143, 0.579266, 0.080704], [0.093272, 0.758911, 0.199434],
                     [0.232652, 0.557343, 0.409012], [0.448955, 0.296216, 0.682692], [0.712690, 0.110491, 0.689115],
                     [0.895449, 0.093331, 0.404291], [0.971813, 0.098162, 0.201924], [0.970945, 0.098050, 0.139347]],
                    index=MAT, columns=["Factor 1", "Factor 2", "Factor 3"])
fig, ax = plt.subplots(figsize=(6, 4.6))
sns.heatmap(load, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.6, ax=ax, cbar_kws={"label": "Loading"})
ax.set_title("Factor loadings by maturity", fontweight="bold", loc="left")
ax.set_ylabel("")
save(fig, "loadings.png")

# 4) variance explained
fig, ax = plt.subplots(figsize=(6.5, 3.6))
prop = [38.5, 16.1, 15.3]
bars = ax.bar(["Factor 1\n(long end)", "Factor 2\n(front end)", "Factor 3\n(2Y to 5Y)"], prop, color=[BLUE, ORANGE, GREEN])
for b, v in zip(bars, prop):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")
ax.set_ylim(0, 48)
ax.set_ylabel("Variance explained (%)")
ax.set_title("Three factors explain 69.8% of the variance", fontweight="bold", loc="left")
save(fig, "variance.png")

# 5) train vs test reconstruction error per maturity
rm = pd.DataFrame({"train": [0.937475, 0.755583, 0.482264, 0.631813, 0.477925, 0.018404, 0.153848, 0.035116, 0.153380],
                   "test": [2.570683, 1.559187, 0.840118, 1.461907, 0.782799, 0.022608, 0.181637, 0.048199, 0.196346]}, index=MAT)
x, w = np.arange(9), 0.38
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x - w / 2, rm["train"], w, label="Train 2010-2019 (overall RMSE 0.512)", color=BLUE)
ax.bar(x + w / 2, rm["test"], w, label="Test 2020-2024 (overall RMSE 1.182)", color=ORANGE)
ax.set_xticks(x)
ax.set_xticklabels(MAT)
ax.set_ylabel("Reconstruction RMSE (standardized)")
ax.legend(frameon=False)
ax.set_title("Out-of-sample: the factor model breaks down at the front end", fontweight="bold", loc="left")
save(fig, "reconstruction_rmse.png")

# 6) regimes: size and anomaly rate
reg = ["0\nFront-end /\ndown shock", "1\nLong-end\ndominant", "2\nBaseline\n(normal)", "3\nHigh stress"]
size = np.array([441, 816, 2382, 112])
anom = np.array([30, 8, 8, 29])
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].bar(reg, size, color=[ORANGE, BLUE, GREY, RED])
for i, v in enumerate(size):
    axs[0].text(i, v + 40, f"{v:,}", ha="center", fontweight="bold")
axs[0].set_ylabel("Days")
axs[0].set_title("Days per regime (3,751 total)", fontweight="bold", loc="left")
rate = anom / size * 100
axs[1].bar(reg, rate, color=[ORANGE, BLUE, GREY, RED])
for i, (v, a, s) in enumerate(zip(rate, anom, size)):
    axs[1].text(i, v + 0.6, f"{v:.1f}%\n({a} of {s})", ha="center", fontsize=9, fontweight="bold")
axs[1].set_ylim(0, 33)
axs[1].set_ylabel("Share of days flagged as tail events (%)")
axs[1].set_title("Tail events concentrate in stress regimes", fontweight="bold", loc="left")
save(fig, "regimes.png")

# 7) factor shock volatility, normal vs anomaly days
fig, ax = plt.subplots(figsize=(7, 3.8))
vol = pd.DataFrame({"Normal days": [0.995, 1.149, 1.071], "Tail-event days": [2.495, 7.486, 3.929]}, index=["Factor 1", "Factor 2", "Factor 3"])
vol.plot.bar(ax=ax, color=[GREY, RED], rot=0, width=0.7)
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=9)
ax.set_ylabel("Std. dev. of factor shock")
ax.legend(frameon=False)
ax.set_title("Tail events are mostly front-end and curvature shocks", fontweight="bold", loc="left")
save(fig, "anomaly_volatility.png")
print("figures written to", IMG)
