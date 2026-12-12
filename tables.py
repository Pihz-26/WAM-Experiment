"""Generate the exhaustive sensor table and paired run ledger from saved measurements."""

from pathlib import Path

import pandas as pd


def label(name):
    fixed = {
        "Aperture": "Aperture (max)",
        "Aperture-2mm": "Aperture (2 mm)",
        "HandZ": "Hand rise",
        "Never": "Continue",
        "Always": "Always retry",
    }
    if name in fixed:
        return fixed[name]
    a, b, c = name.split("-")
    return " ".join(
        [
            a,
            {"pix": "RGB", "cls": "CLS", "patch": "grid"}[b],
            {
                "dose": "progress",
                "time": "clock",
                "static": "static",
                "motion": "motion",
                "supervised": "both",
                "slick": "slip",
                "delay": "delay",
            }[c],
        ]
    )


def fmt(x):
    return ("%.3f" % x).lstrip("0")


def monitor():
    m = pd.read_csv("results/monitors.csv").set_index(["model", "task", "t"])
    lines = []
    base = ["Never", "Always", "HandZ", "Aperture", "Aperture-2mm"]
    groups = (
        [base]
        + [
            [v + "-" + rep + "-" + m for m in ("static", "motion", "time", "dose")]
            for v in ("Ext", "Wrist")
            for rep in ("pix", "cls", "patch")
        ]
        + [
            [
                v + "-cls-" + m
                for v in ("Ext", "Wrist")
                for m in ("supervised", "slick", "delay")
            ]
        ]
    )
    names = sum(groups, [])
    assert set(names) == set(m.index.unique(0))
    for name in names:
        if name in [g[0] for g in groups[1:]]:
            lines.append(r"\specialrule{.25pt}{.7pt}{.7pt}")
        cab = m.loc[name, "cabinet", 32]
        rack = m.loc[name, "rack", 32]
        row = [label(name)]
        for task, x in zip(["cabinet", "rack"], [cab, rack]):
            row += [
                str(round(100 * m.loc[name, task, t].balanced)) for t in (8, 16, 24, 32)
            ]
            row += [fmt(x.auc), str(int(x.clean)), str(int(x.slick)), str(int(x.delay))]
        row += [str(round(cab.success * 75)), f"{cab.steps:.1f}"]
        lines.append(" & ".join(row) + r" \\")
    Path("paper/monitors.tex").write_text("\n".join(lines) + "\n")


def ledger():
    if not Path("results/closed.csv").exists():
        return
    d = pd.read_csv("results/closed.csv")
    p = pd.read_csv("results/chunks.csv")
    lines = []
    for i in sorted(d.i.unique()):
        if i == 13:
            lines.append(r"\midrule")
        a, b = [d[(d.i == i) & (d.perturbed == v)].iloc[0] for v in [0, 1]]
        row = [str(i), str(int(a.fork))]
        for x in [a, b]:
            row += [str(int(x.steps)), str(int(x.success)), f"{x.after24 * 100:.2f}"]
        row += [str(int(b.alarm - b.fork)) if b.alarm <= b.fork + 24 else "--"]
        row += [f"{b[k]:.2f}" for k in ["normal", "fast", "boundary"]]
        for h in [10, 32]:
            for c in ["clean", "slick"]:
                row.append(
                    f"{100 * p[(p.i == i) & (p.h == h) & (p.rgb == c) & (p.state == c)].iloc[0].height:.2f}"
                )
        lines.append(" & ".join(row).replace("-0.00", "0.00") + r" \\")
    Path("paper/ledger.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    monitor()
    ledger()
