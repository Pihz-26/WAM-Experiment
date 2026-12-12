"""Fit clean trajectory prototypes and compare prospective retry decisions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def collect():
    rows = []
    data = []
    for f in sorted(Path("runs").glob("*_0.npz")):
        task, i, fault, _ = f.stem.split("_")
        i = int(i)
        if i == 0:
            continue
        split = "test" if i % 2 else ("fit" if i <= 24 else "cal")
        a = dict(np.load(f))
        u = a["proprio"]
        fail = a["delta"][-1] < 0.5 * (u[-1, 2] - u[0, 2])
        row = dict(
            task=task,
            i=i,
            fault=fault,
            split=split,
            fail=int(fail),
            rise=a["delta"][-1],
            dz=u[-1, 2] - u[0, 2],
        )
        if task == "cabinet":
            b = dict(np.load(str(f).replace("_0.npz", "_1.npz")))
            for k in ["rgb", "commands", "delta", "proprio"]:
                assert np.array_equal(a[k], b[k]), (k, f)
            for j, r in enumerate([a, b]):
                for k in ["steps", "success"]:
                    row[k + str(j)] = r[k].item()
        a.update(dict(np.load("features/" + f.name)))
        a["pix"] = (
            a["rgb"]
            .astype("f")
            .reshape(5, 2, 32, 3, 32, 3, 3)
            .mean((3, 5))
            .reshape(5, 2, -1)
            / 255.0
        )
        rows.append(row)
        data.append(a)
    df = pd.DataFrame(rows)
    assert len(df) == 222
    df.to_csv("results/episodes.csv", index=False)
    return df, {
        k: np.stack([a[k] for a in data]).astype(float)
        for k in ["pix", "patch", "cls", "proprio", "commands", "delta"]
    }


def scores(df, x):
    fit = (df.split == "fit") & (df.fail == 0)
    cal = (df.split == "cal") & (df.fail == 0)
    assert fit.sum() == cal.sum() == 12
    train = df.split == "fit"
    allscores = []

    def report(model, t, score, threshold=None):
        threshold = score[cal].max() if threshold is None else threshold
        allscores.append(
            pd.DataFrame(
                dict(
                    model=model,
                    t=8 * t,
                    score=score,
                    threshold=threshold,
                    retry=(score > threshold).astype(int),
                ),
                index=df.index,
            )
        )

    def mse(y):
        return np.mean(y * y, axis=-1)

    for t in range(1, 5):
        p = x["proprio"]
        gap = p[:, t, 3] - p[:, t, 4]
        report("Aperture", t, abs(gap - gap[fit].mean()))
        report("Aperture-2mm", t, abs(gap - gap[fit].mean()), 0.002)
        report(
            "HandZ",
            t,
            abs((p[:, t, 2] - p[:, 0, 2]) - (p[fit, t, 2] - p[fit, 0, 2]).mean()),
        )
        report("Never", t, np.zeros(len(df)), 0.5)
        report("Always", t, np.ones(len(df)), 0.5)
        dose = x["commands"][:, : 8 * t, 2].sum(1) / 2
        assert np.allclose(dose, np.where(df.task == "cabinet", t, t / 2))
        for view, v in [("Ext", 0), ("Wrist", 1)]:
            for rep in ["pix", "cls", "patch"]:
                z = x[rep][:, :, v]
                change = z - z[:, 0:1]
                ref = change[fit].mean(0)
                j = np.floor(dose).astype(int)
                target = ref[j] + (dose - j)[:, None] * (
                    ref[np.minimum(j + 1, 4)] - ref[j]
                )
                tag = view + "-" + rep
                report(tag + "-dose", t, mse(change[:, t] - target))
                report(tag + "-time", t, mse(change[:, t] - ref[t]))
                report(tag + "-static", t, mse(z[:, t] - z[fit, t].mean(0)))
                report(tag + "-motion", t, mse(change[:, t]))
                if rep == "cls":
                    model = LogisticRegression(C=1, max_iter=2000).fit(
                        z[train, t], df.fail[train]
                    )
                    report(
                        tag + "-supervised", t, model.predict_proba(z[:, t])[:, 1], 0.5
                    )
                    for f in ["slick", "delay"]:
                        mask = train & (df.fault.isin(["clean", f]))
                        clf = LogisticRegression(C=1, max_iter=2000).fit(
                            z[mask, t], df.fail[mask]
                        )
                        report(tag + "-" + f, t, clf.predict_proba(z[:, t])[:, 1], 0.5)
    out = pd.concat(allscores)
    return out.join(df).query('split=="test"')


def summarize(s):
    rows = []
    for (task, t, m), g in s.groupby(["task", "t", "model"]):
        row = dict(task=task, t=t, model=m, auc=roc_auc_score(g.fail, g.score))
        for f, d in g.groupby("fault"):
            row[f] = d.retry.sum()
        row["balanced"] = (
            1 - row["clean"] / 25 + (row["delay"] + row["slick"]) / 50
        ) / 2
        if task == "cabinet" and t == 32:
            for k in ["success", "steps"]:
                v = np.where(g.retry, g[k + "1"], g[k + "0"])
                row[k] = v.mean()
                for f in ["clean", "slick", "delay"]:
                    row[k + f] = v[g.fault == f].mean()
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df, x = collect()
    assert (df.fail == (df.fault != "clean")).all()
    s = scores(df, x)
    s.to_csv("results/decisions.csv.gz", index=False)
    r = summarize(s)
    r.to_csv("results/monitors.csv", index=False)
    print(r[r.t == 32].round(3).iloc[:, :10].to_string(index=False))
