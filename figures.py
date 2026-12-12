import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#233342",
        "axes.titleweight": "bold",
        "axes.titlesize": 9,
        "axes.titlecolor": "#233342",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    }
)
blue, red = "#146879", "#c54c23"
ids = range(1, 50, 2)
fig = plt.figure(figsize=(7, 2.35))
grid = fig.add_gridspec(
    2,
    4,
    width_ratios=[1, 1, 0.18, 3.1],
    wspace=0.06,
    hspace=0.06,
    left=0.06,
    right=0.985,
    bottom=0.16,
    top=0.89,
)
ax = fig.add_subplot(grid[:, 3])
for j, (k, l, c) in enumerate([("clean", "Held", blue), ("slick", "Slipped", red)]):
    z = np.load("inputs/01_" + k + ".npz")
    for v, key in enumerate(["agentview", "wrist"]):
        a = fig.add_subplot(grid[j, v])
        a.imshow(z[key])
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_visible(False)
        if not j:
            a.set_title(["External", "Wrist"][v], pad=4)
        if not v:
            a.set_ylabel(l, color=c, weight="bold", labelpad=3)
    seq = np.stack(
        [np.load(f"executed/{i:02}_{k}.npz")["trace"][:, 5] * 100 for i in ids]
    )
    for line in seq:
        ax.plot(range(1, 33), line, color=c, lw=0.55, alpha=0.21)
    ax.plot(range(1, 33), seq.mean(0), lw=1.8, label=l, color=c)
ax.set_title("Bottle height during the DreamWAM chunk", pad=4)
ax.axhline(5, ls=":", c="#737373", lw=0.85)
ax.axvline(10, ls="--", c="#737373", lw=0.8)
ax.set(
    xlim=(1, 32),
    xticks=[1, 5, 10, 15, 20, 25, 32],
    xlabel="Executed actions",
    ylabel="Rise (cm)",
    ylim=(-1, 30),
)
ax.set_xlabel("Executed actions", labelpad=1)
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7, handlelength=1.3)
fig.savefig("paper/paired.pdf")
plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(7, 2.28))
df = pd.read_csv("results/chunks.csv")
for j, h in enumerate([10, 32]):
    ax = axs[j]
    for i in ids:
        g = df[(df.i == i) & (df.h == h)]
        ax.plot(range(4), g.z, color="#89949a", lw=0.6, alpha=0.4)
    for n, (v, c) in enumerate(zip(["clean", "slick"], [blue, red])):
        g = df[(df.rgb == v) & (df.h == h)]
        ax.plot(
            np.arange(2) + 2 * n,
            g.groupby("state").z.mean(),
            color=c,
            marker="o",
            lw=2.2,
            ms=4,
        )
    ax.set_xticks(range(4), ["H / H", "H / S", "S / H", "S / S"])
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(-0.75, 1)
    ax.set_xlabel("RGB / robot state", labelpad=2)
    ax.set_title(f"First {h} actions" if j == 0 else "Full chunk")
    ax.axhline(0, color="#85929d", ls=":", lw=0.7)
    ax.tick_params(length=0)
axs[0].set_ylabel("Mean vertical command")
fig.tight_layout(pad=0.65)
fig.savefig("paper/cross.pdf")
plt.close(fig)
r = pd.read_csv("results/monitors.csv")
fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
ms = [
    "Wrist-cls-supervised",
    "Ext-cls-supervised",
    "Ext-patch-dose",
    "Ext-patch-time",
    "Aperture-2mm",
]
for ax, task, title in zip(
    axes, ["cabinet", "rack"], ["Cabinet", "Rack at half speed"]
):
    for i, (m, label, c) in enumerate(
        zip(
            ms,
            ["Wrist probe", "External probe", "Progress", "Clock", "Aperture"],
            [blue, "#748cc4", red, "#945585", "#333333"],
        )
    ):
        g = r[(r.task == task) & (r.model == m)]
        ax.plot(
            g.t,
            g.balanced,
            label=label,
            color=c,
            marker="os^Dx"[i],
            ls="--" if i in [1, 3] else "-",
            lw=1.3,
            ms=4,
        )
    ax.set_xticks([8, 16, 24, 32])
    ax.set_title(title)
    ax.set_xlabel("Lift tick", labelpad=1)
    ax.set_ylim(0.36, 1.04)
    ax.grid(axis="y", lw=0.4, color="#dddddd")
    ax.tick_params(length=0, pad=3)
axes[0].set_ylabel("Balanced accuracy")
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    frameon=False,
    ncol=5,
    fontsize=7,
)
fig.subplots_adjust(left=0.09, right=0.98, bottom=0.29, top=0.88, wspace=0.2)
fig.savefig("paper/time.pdf")
