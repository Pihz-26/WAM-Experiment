"""Paired receding-horizon, event-conditioned sensing and latency audit."""

import argparse
from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def wilson(x, n):
    z = 1.95996398454
    center = (x + 0.5 * z * z) / (n + z * z)
    delta = z * sqrt(x * (1 - x / n) + 0.25 * z * z) / (n + z * z)
    return center - delta, center + delta


def load(partial):
    gap = []
    for i in range(2, 25, 2):
        p = np.load(f"runs/cabinet_{i:02}_clean_0.npz")["proprio"]
        gap.append(p[-1, 3] - p[-1, 4])
    nominal = np.mean(gap)
    records = []
    for i in range(1, 50, 2):
        if partial and not Path(f"brakes/{i:02}_1.npz").exists():
            break
        xs = [dict(np.load(f"onpolicy/{i:02}_{j}.npz")) for j in [0, 1]]
        e = int(xs[0]["event"])
        assert e == xs[1]["event"] and e > 0
        assert np.array_equal(xs[0]["trace"][:e], xs[1]["trace"][:e])
        assert np.array_equal(
            xs[0]["chunks"][: (e + 9) // 10], xs[1]["chunks"][: (e + 9) // 10]
        )
        for j, x in enumerate(xs):
            y = np.load(f"brakes/{i:02}_{j}.npz")
            tr = x["trace"]
            assert len(tr) >= e + 24
            assert np.array_equal(y["normal"], tr[: e + 24, :3])
            assert np.flatnonzero(tr[:, 2] >= 0.02)[0] + 1 == e
            assert len(tr) <= 200 and (len(tr) == 200 or x["success"][-1] == 1)
            height = tr[e + 23, 2]
            a = int(y["alarm"])
            row = dict(
                i=i,
                perturbed=j,
                fork=e,
                steps=len(tr),
                success=int(x["success"][-1]),
                after24=height,
                low=int(height <= 0.01),
                alarm=a,
                active=int(a < e + 24),
                at_alarm_cm=np.linalg.norm(tr[a - 1, :2]) * 100
                if a < e + 24
                else np.nan,
                delay=min(10 * ((a + 9) // 10), e + 24) - min(a, e + 24),
            )
            for h in [8, 16, 24]:
                g = tr[e + h - 1, -2] - tr[e + h - 1, -1]
                row["gap" + str(h)] = g
                row["flag" + str(h)] = int(abs(g - nominal) > 0.002)
            for k in ["normal", "fast", "boundary"]:
                row[k] = np.linalg.norm(y[k][-1, :2]) * 100
            records.append(row)
    return pd.DataFrame(records)


def summarize(r):
    a = r[r.perturbed == 0].reset_index(drop=True)
    b = r[r.perturbed == 1].reset_index(drop=True)
    print("pairs", len(a), "success", a.success.sum(), b.success.sum())
    w = np.sum(a.success > b.success)
    l = np.sum(a.success < b.success)
    if w + l:
        print("discordant", w, l, "exact two-sided p", binomtest(w, w + l).pvalue)
    for m in [a, b, b[b.i < 13], b[b.i >= 13]]:
        if len(m):
            print(
                "n, successes, low, low-success, alarms",
                len(m),
                m.success.sum(),
                m.low.sum(),
                (m.low * m.success).sum(),
                m.active.sum(),
            )
    for h in [0.005, 0.01, 0.02]:
        m = b[b.after24 <= h]
        if len(m):
            print(
                "threshold",
                h,
                "recovered",
                m.success.sum(),
                len(m),
                wilson(m.success.sum(), len(m)),
            )
    for h in [8, 16, 24]:
        print("aperture", h, pd.crosstab(r.low, r["flag" + str(h)]).to_dict())
    sub = b[b.i >= 13]
    if len(sub):
        print("brake", sub[["normal", "fast", "boundary"]].mean())
        for m in ["boundary", "normal"]:
            delta = (sub[m] - sub.fast).to_numpy()
            print(
                m,
                "minus fast",
                delta.mean(),
                np.quantile(
                    np.random.default_rng(7).choice(delta, (10000, len(delta))).mean(1),
                    [0.025, 0.975],
                ),
                "changed",
                sum(abs(delta) > 1e-6),
            )
        print("actual earlier", sum(sub.delay > 0))
    print(
        b[
            [
                "i",
                "fork",
                "steps",
                "success",
                "after24",
                "alarm",
                "normal",
                "fast",
                "boundary",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


def plot(r):
    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.15), sharey=True)
    for ax, i, title in zip(
        axes, [1, 3, 5], ["Drop without recovery", "Drop and re-lift", "Lift retained"]
    ):
        for j, color in enumerate(["#15697a", "#bb4722"]):
            a = np.load(f"onpolicy/{i:02}_{j}.npz")
            h = a["trace"][:, 2] * 100
            e = int(a["event"])
            ax.plot(np.arange(1, len(h) + 1) - e, h, color=color, lw=1.4)
            ax.plot(
                len(h) - e,
                h[-1],
                marker="o" if a["success"][-1] else "x",
                ms=4,
                color=color,
            )
        ax.axvspan(0, 24, color="#cec4ad", alpha=0.4, lw=0)
        ax.set_title(f"ID {i}  /  {title}", fontsize=8, weight="bold")
        ax.set(xlim=(-15, 162), ylim=(-2, 36), xticks=[0, 24, 80, 150])
        ax.set_xlabel("Ticks after fork")
        ax.grid(axis="y", color="#dddddd", lw=0.45)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Bottle rise (cm)")
    fig.tight_layout(pad=0.55)
    fig.savefig("paper/policy.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    partial = p.parse_args().partial
    r = load(partial)
    summarize(r)
    plot(r)
    if not partial:
        r.to_csv("results/closed.csv", index=False)
