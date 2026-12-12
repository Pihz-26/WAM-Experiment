"""Matched action sensitivity and realised outcomes. No model invocation."""

from pathlib import Path

import numpy as np
import pandas as pd


def table():
    rows = []
    for i in range(1, 50, 2):
        for a in ["clean", "slick"]:
            for b in ["clean", "slick"]:
                x = np.load(f"actions/{i:02}_{a}_{b}.npy")
                for h in [10, 32]:
                    s = x[:h]
                    r = dict(
                        i=i,
                        rgb=a,
                        state=b,
                        h=h,
                        x=s[:, 0].mean(),
                        y=s[:, 1].mean(),
                        z=s[:, 2].mean(),
                        opening=(s[:, 6] < 0).any(),
                        openfrac=(s[:, 6] < 0).mean(),
                    )
                    if a == b:
                        y = np.load(f"executed/{i:02}_{a}.npz")
                        r.update(
                            dz=y["trace"][h - 1, 2] - y["eef0"][2],
                            height=y["trace"][h - 1, 5],
                            lifted=int(y["trace"][h - 1, 5] > 0.05),
                            peak=y["trace"][:h, 5].max(),
                        )
                    rows.append(r)
    frame = pd.DataFrame(rows)
    frame.to_csv("results/chunks.csv", index=False)
    print(frame.groupby(["h", "rgb", "state"]).mean().round(4).to_string())
    pairs = []
    rng = np.random.default_rng(77)
    for h in [10, 32]:

        def act(a, b):
            return np.stack(
                [
                    np.load(f"actions/{i:02}_{a}_{b}.npy")[:h, :3]
                    for i in range(1, 50, 2)
                ]
            )

        cc, cs, sc, ss = [
            act(a, b) for a in ["clean", "slick"] for b in ["clean", "slick"]
        ]

        def d(x, y):
            return np.abs(x - y).mean((1, 2))

        image = (d(cc, sc) + d(cs, ss)) / 2
        state = (d(cc, cs) + d(sc, ss)) / 2
        for key, v in [
            ("image", image),
            ("state", state),
            ("image-state", image - state),
            ("joint", d(cc, ss)),
            ("zshift", (ss - cc)[:, :, 2].mean(1)),
        ]:
            lo, hi = np.quantile(rng.choice(v, (10000, len(v))).mean(1), [0.025, 0.975])
            pairs.append([h, key, v.mean(), lo, hi, (v > 0).sum()])
    p = pd.DataFrame(pairs, columns="h contrast mean low high positive".split())
    p.to_csv("results/effects.csv", index=False)
    print(p.round(5))


def policy():
    rows = []
    for f in sorted(Path("onpolicy").glob("*.npz")):
        i, b = f.stem.split("_")
        z = np.load(f)
        e = int(z["event"])
        h = z["trace"][:, 2]
        rows.append(
            [
                int(i),
                int(b),
                e,
                len(h),
                int(z["success"][-1]),
                h.max(),
                h[-1],
                h[min(e + 23, len(h) - 1)] if e >= 0 else np.nan,
            ]
        )
    p = pd.DataFrame(
        rows, columns="i perturbed fork steps success peak final after24".split()
    )
    print(p.round(4))
    if len(p) == 50:
        p.to_csv("results/onpolicy.csv", index=False)


if __name__ == "__main__":
    table()
    policy()
