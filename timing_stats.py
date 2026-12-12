"""Horizontal displacement and vertical position under timed interventions."""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

df = pd.read_csv("results/closed.csv").query("perturbed==1").copy()
keys = ["d0", "d2", "d4", "d8", "d16"]
for n in df.index:
    i = int(df.loc[n, "i"])
    x = np.load(f"timing/{i:02}.npz")
    j = int(df.loc[n, "fork"])
    tr = np.load(f"onpolicy/{i:02}_1.npz")["trace"]
    for k in keys:
        v = x[k[1:]]
        assert len(v) == j + 24
        assert np.array_equal(v[: j + int(k[1:])], tr[: j + int(k[1:]), :3])
        df.loc[n, k] = np.linalg.norm(v[-1, :2]) * 100
        df.loc[n, k + "z"] = v[-1, 2] * 100
df.to_csv("results/timing.csv", index=False)
for g in [df, df[df.low == 1]]:
    print(len(g), g[keys + ["normal", "fast", "boundary"]].mean().round(5).to_dict())
    print([(g[k + "z"] <= 1).sum() for k in keys])
sub = df.query("low==1")
a = sub.query("success==1").normal
b = sub.query("success==0").normal
print("distances", a.median(), b.median(), a.mean(), b.mean(), mannwhitneyu(a, b))
print("not low", df.query("low==0")[["i", "after24", "success"]])
print("change", abs(df.boundary - df.fast).max())
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.05))
for j, (v, lab, c) in enumerate(
    [(a, "Recovered", "#146879"), (b, "Timed out", "#c54c23")]
):
    ax[0].scatter(
        v,
        j + np.random.default_rng(j).uniform(-0.115, 0.115, len(v)),
        s=18,
        color=c,
        edgecolor="white",
        lw=0.4,
    )
    ax[0].plot([v.median()] * 2, [j - 0.25, j + 0.25], color="#162834", lw=1.4)
ax[0].set(
    yticks=[0, 1],
    yticklabels=["Recovered", "Timed out"],
    ylim=(-0.55, 1.55),
    xlabel="Horizontal displacement (cm)",
    xlim=(-0.5, 21),
)
ax[0].set_title("Observed low bottles (n = 20)", fontsize=9, weight="bold")
for row in df[keys].values:
    ax[1].plot([0, 2, 4, 8, 16], row, color="#999999", alpha=0.45, lw=0.55)
ax[1].plot([0, 2, 4, 8, 16], df[keys].mean(), color="#146879", lw=1.7, marker="o", ms=3)
ax[1].set(
    xlabel="Ticks from friction change to override",
    ylabel="Displacement (cm)",
    xticks=[0, 2, 4, 8, 16],
    ylim=(0, 22),
)
ax[1].set_title("Privileged timing sweep (n = 25)", fontsize=9, weight="bold")
fig.tight_layout(pad=0.65)
fig.savefig("paper/offset.pdf")
