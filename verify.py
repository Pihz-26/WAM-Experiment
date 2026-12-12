"""Independent checks of published quantities and observed paired endpoints."""

from pathlib import Path
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose as eq
from sklearn.metrics import roc_auc_score


def frame(k):
    return pd.read_csv("results/" + k + ".csv")


def verify():
    ids = list(range(1, 50, 2))
    p = frame("closed")
    assert len(p) == 50 and not p.duplicated(["i", "perturbed"]).any()
    assert sorted(p.i.unique()) == ids
    a, b = (p[p.perturbed == j].set_index("i") for j in (0, 1))
    assert (
        a.success.sum(),
        b.success.sum(),
        b.low.sum(),
        b[b.low == 1].success.sum(),
    ) == (24, 8, 20, 7)
    assert (a.success >= b.success).all()
    eq(p.low, (p.after24 <= 0.01).astype(int))
    for i in ids:
        obs = []
        for j in (0, 1):
            suffix = f"{i:02}_{j}.npz"
            with np.load("onpolicy/" + suffix) as z:
                t = z["trace"]
                e = int(z["event"])
                assert np.all(np.isfinite(z["chunks"]))
                obs.append(t[:e])
                row = (a, b)[j].loc[i]
                assert (
                    e == row.fork
                    and row.steps == len(t)
                    and int(z["success"][-1]) == row.success
                )
                eq(t[e + 23, 2], row.after24, atol=1e-12)
            with np.load("brakes/" + suffix) as z:
                for key in ["normal", "fast", "boundary"]:
                    eq(np.linalg.norm(z[key][-1, :2]) * 100, row[key])
                assert np.array_equal(z["normal"], t[: e + 24, :3])
        assert np.array_equal(*obs)
        with np.load(f"timing/{i:02}.npz") as z:
            for k in [0, 2, 4, 8, 16]:
                assert np.array_equal(z[str(k)][: e + k], t[: e + k, :3])
    print("PASS: 25 policy pairs, common histories, terminal and timed outcomes")
    m = frame("monitors")
    d = pd.read_csv("results/decisions.csv.gz")
    assert len(m) == 280 and len(d) == 21000
    assert (d.retry == (d.score > d.threshold)).all()
    assert set(d.i) == set(ids)
    for r in m.itertuples():
        g = d[(d.model == r.model) & (d.t == r.t) & (d.task == r.task)]
        assert len(g) == 75 and not g.duplicated(["i", "fault"]).any()
        eq(roc_auc_score(g.fail, g.score), r.auc, atol=1e-12)
        eq((g.retry == g.fail).groupby(g.fail).mean().mean(), r.balanced)
        if r.task == "cabinet" and r.t == 32:
            eq((g.success0 + (g.success1 - g.success0) * g.retry).mean(), r.success)
            eq((g.steps0 + (g.steps1 - g.steps0) * g.retry).mean(), r.steps)
    print("PASS: 35 monitor settings x 4 ticks x 2 conditions, 21,000 decisions")
    chunks = frame("chunks")
    assert len(chunks) == 200
    for row in chunks.itertuples():
        x = np.load(f"actions/{row.i:02}_{row.rgb}_{row.state}.npy")
        assert x.shape == (32, 7) and np.isfinite(x).all()
        eq(x[: row.h, 2].mean(), row.z, atol=1e-6)
        if row.rgb == row.state:
            t = np.load(f"executed/{row.i:02}_{row.rgb}.npz")["trace"]
            eq(t[row.h - 1, 5], row.height, atol=1e-12)
            eq(t[: row.h, 5].max(), row.peak, atol=1e-12)
        else:
            assert np.isnan(row.height)
    print("PASS: 100 action arrays, 50 matched executions, 2 horizons")
    if Path("runs").exists():
        for i in range(1, 50):
            for fault in ["clean", "slick", "delay"]:
                k = f"runs/cabinet_{i:02}_{fault}"
                with np.load(k + "_0.npz") as left, np.load(k + "_1.npz") as right:
                    for key in ["commands", "proprio", "delta", "rgb"]:
                        assert np.array_equal(left[key], right[key])
        print("PASS: 147 continuation pairs match exactly before retry")


if __name__ == "__main__":
    verify()
