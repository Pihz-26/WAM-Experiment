#!/usr/bin/env python3
"""Generate LaTeX tables directly from wam_results/verified_summary.json."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SUMMARY = json.loads((ROOT / "wam_results" / "verified_summary.json").read_text())
OUT = ROOT / "paper_v2"

TASK_NAMES = [
    "0: Open middle drawer",
    "1: Open top drawer \\& put bowl",
    "2: Push plate to front",
    "3: Put bowl on plate",
    "4: Put bowl on stove",
    "5: Put bowl on cabinet",
    "6: Put cream cheese in bowl",
    "7: Put wine bottle on rack",
    "8: Put wine bottle on cabinet",
    "9: Turn on stove",
]


def fmt_ms(vals: list[float], show_n: bool = False) -> str:
    if not vals:
        return "---"
    if len(vals) == 1:
        return f"{vals[0]:.1f}\\%"
    s = f"{np.mean(vals):.1f} $\\pm$ {np.std(vals, ddof=1):.1f}\\%"
    return f"{s} ($n={len(vals)}$)" if show_n else s


def write_multiseed_table() -> None:
    sw = SUMMARY["arch_sweep"]
    ms = SUMMARY.get("multiseed", {})

    # C* seeds 0,1,2
    cs_clean = [100 * sw["C_star"]["clean"]["sr"]]
    cs_push = [100 * sw["C_star"]["push"]["sr"]]
    cs_slip = []
    if "cstar_s0_slip" in ms:
        cs_slip.append(100 * ms["cstar_s0_slip"]["sr"])
    for s in [1, 2]:
        if f"cstar_s{s}_clean" in ms:
            cs_clean.append(100 * ms[f"cstar_s{s}_clean"]["sr"])
        if f"cstar_s{s}_pre_grasp_push" in ms:
            cs_push.append(100 * ms[f"cstar_s{s}_pre_grasp_push"]["sr"])
        if f"cstar_s{s}_post_grasp_slip" in ms:
            cs_slip.append(100 * ms[f"cstar_s{s}_post_grasp_slip"]["sr"])

    # E1 (no dustbin) seeds 0,1,2
    e1_clean = [100 * sw["E1"]["clean"]["sr"]]
    e1_push = [100 * sw["E1"]["push"]["sr"]]
    e1_slip = []
    for s in [1, 2]:
        if f"e1_s{s}_clean" in ms:
            e1_clean.append(100 * ms[f"e1_s{s}_clean"]["sr"])
        if f"e1_s{s}_pre_grasp_push" in ms:
            e1_push.append(100 * ms[f"e1_s{s}_pre_grasp_push"]["sr"])
        if f"e1_s{s}_post_grasp_slip" in ms:
            e1_slip.append(100 * ms[f"e1_s{s}_post_grasp_slip"]["sr"])

    n_cs = len(cs_clean)
    n_e1 = len(e1_clean)
    cs_avg = [0.5 * (c + p) for c, p in zip(cs_clean, cs_push)]
    e1_avg = [0.5 * (c + p) for c, p in zip(e1_clean, e1_push)]

    tex = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Model (3 seeds) & Clean & Sched.\ Push & Sched.\ Slip & Clean/Push Avg \\",
        r"\midrule",
        f"E1 (no Dustbin) & {fmt_ms(e1_clean)} & \\textbf{{{fmt_ms(e1_push)}}} & \\textbf{{{fmt_ms(e1_slip, show_n=True)}}} & {fmt_ms(e1_avg)} \\\\",
        f"$C^\\star$ (E1+Dustbin) & \\textbf{{{fmt_ms(cs_clean)}}} & {fmt_ms(cs_push)} & {fmt_ms(cs_slip, show_n=True)} & \\textbf{{{fmt_ms(cs_avg)}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        f"\\caption{{\\textbf{{Multi-seed exploratory check of $C^\\star$ vs.\\ E1 (mean $\\pm$ sample SD, \\texttt{{ddof=1}}, 50 episodes/seed).}} Per-seed Clean/Push/Slip SRs: E1 = (72/78/---, 70/70/70, 60/72/70); $C^\\star$ = (84/86/68, 52/56/44, 76/70/76). Bold marks the higher mean per column. While $C^\\star$ attains the peak single seed (84/86\\%), 3-seed Clean/Push averages are virtually tied (+0.3\\,pp) with 3.5$\\times$ wider sample SD (15.6\\% vs.\\ 4.5\\%); E1 Slip has $n=2$ (seed 0 not run).}}",
        r"\label{tab:multiseed}",
        r"\end{table}",
    ]
    (OUT / "tab_multiseed.tex").write_text("\n".join(tex) + "\n")


def write_lang_table() -> None:
    lang = SUMMARY["language"]
    ms = SUMMARY.get("multiseed", {})

    l39_c = [100 * lang["l39_s0_clean"]["sr"]]
    l39_p = [100 * lang["l39_s0_push"]["sr"]]
    l39_para = [100 * lang["l39_s0_para"]["sr"]]
    l39_lat = [lang["l39_s0_clean"]["p50_ms"]]
    if "l39_s1_clean" in ms:
        l39_c.append(100 * ms["l39_s1_clean"]["sr"])
        l39_lat.append(ms["l39_s1_clean"]["p50_ms"])
    if "l39_s1_push" in ms:
        l39_p.append(100 * ms["l39_s1_push"]["sr"])
    if "l39_s1_paraphrase" in ms:
        l39_para.append(100 * ms["l39_s1_paraphrase"]["sr"])

    n_l39 = len(l39_c)
    tex = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Model & Params & Clean & Push & Para. & P50 (ms) \\",
        r"\midrule",
        f"C10 (Fixed Task ID) & 117.7M & {100*lang['c10_clean']['sr']:.1f}\\% & {100*lang['c10_push']['sr']:.1f}\\% & --- & {lang['c10_clean']['p50_ms']:.1f} \\\\",
        f"R2-H10 (10-Layer QSA) & 117.7M & {100*lang['r2_h10_clean']['sr']:.1f}\\% & {100*lang['r2_h10_push']['sr']:.1f}\\% & {100*lang['r2_h10_para']['sr']:.1f}\\% & {lang['r2_h10_clean']['p50_ms']:.1f} \\\\",
        f"\\textbf{{$C^\\star$+L39+SupCon ($n={n_l39}$)}} & \\textbf{{98.8M}} & {fmt_ms(l39_c)} & {fmt_ms(l39_p)} & \\textbf{{{fmt_ms(l39_para)}}} & \\textbf{{{np.mean(l39_lat):.1f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{\textbf{Auxiliary VLM language conditioning check (LIBERO-Goal).} \texttt{R2-H10} drops to 26.7\% on 6 unseen paraphrases covering 3/10 tasks (30 episodes), whereas \texttt{C*+L39+SupCon} ($n=2$, sample SD) reaches 58.3\% while cutting P50 latency by 15.9\% (38.4$\to$32.3\,ms; 18.0\% on seed 0). Note that \texttt{L39+SupCon} jointly changes depth, parameters, SupCon loss, and paraphrase augmentation.}",
        r"\label{tab:lang}",
        r"\end{table}",
    ]
    (OUT / "tab_lang.tex").write_text("\n".join(tex) + "\n")


def write_pertask_table() -> None:
    p22 = SUMMARY["pilot_2x2"]
    sw = SUMMARY["arch_sweep"]
    ms = SUMMARY.get("multiseed", {})

    cols = [
        ("C0", p22["C0_8x8_free"]["per_task"]),
        ("C1", sw["C1"]["clean"]["per_task"]),
        ("E1", sw["E1"]["clean"]["per_task"]),
        ("E2", sw["E2"]["clean"]["per_task"]),
        ("C* s0", sw["C_star"]["clean"]["per_task"]),
        ("C* Push", sw["C_star"]["push"]["per_task"]),
    ]
    if "cstar_s1_clean" in ms and ms["cstar_s1_clean"]["per_task"]:
        cols.append(("C* s1", ms["cstar_s1_clean"]["per_task"]))
    if "cstar_s2_clean" in ms and ms["cstar_s2_clean"]["per_task"]:
        cols.append(("C* s2", ms["cstar_s2_clean"]["per_task"]))

    hdr = " & ".join(c[0] for c in cols)
    col_spec = "l" + "c" * len(cols)
    tex = [
        r"\begin{table*}[t]",
        r"\centering\small",
        f"\\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}",
        r"\toprule",
        f"LIBERO-Goal Task (5 init states each) & {hdr} \\\\",
        r"\midrule",
    ]
    for tid in range(10):
        vals = []
        for _, pt in cols:
            if str(tid) in pt:
                vals.append(f"{100*pt[str(tid)]['sr']:.0f}\\%")
            else:
                vals.append("---")
        tex.append(f"{TASK_NAMES[tid]} & " + " & ".join(vals) + r" \\")
    tex.append(r"\midrule")
    # Overall row
    ov = []
    for _, pt in cols:
        ks = sum(v["k"] for v in pt.values())
        ns = sum(v["n"] for v in pt.values())
        ov.append(f"\\textbf{{{100*ks/ns:.1f}\\%}}" if ns else "---")
    tex.append(r"\textbf{Overall (50 episodes)} & " + " & ".join(ov) + r" \\")
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{\textbf{Per-task LIBERO-Goal closed-loop success rates (5 initial states per task).} All entries are computed directly from saved per-episode JSON evaluation logs.}",
        r"\label{tab:pertask}",
        r"\end{table*}",
    ]
    (OUT / "tab_pertask.tex").write_text("\n".join(tex) + "\n")


def main() -> None:
    write_multiseed_table()
    write_lang_table()
    write_pertask_table()
    print("Generated tab_multiseed.tex, tab_lang.tex, tab_pertask.tex in paper_v2/")


if __name__ == "__main__":
    main()
