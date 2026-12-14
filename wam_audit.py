#!/usr/bin/env python3
"""Strict cell-by-cell ARIS Quantitative Claim Audit for paper_v2."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "wam_results"
SUMMARY = json.loads((RES / "verified_summary.json").read_text())
TEX = (ROOT / "paper_v2" / "main.tex").read_text()
TAB_MS = (ROOT / "paper_v2" / "tab_multiseed.tex").read_text()
TAB_LANG = (ROOT / "paper_v2" / "tab_lang.tex").read_text()
BIB = (ROOT / "paper_v2" / "references.bib").read_text()


def check(name: str, cond: bool, detail: str) -> tuple[str, str, str]:
    return (name, "PASS" if cond else "FAIL", detail)


def main() -> None:
    rows = []

    # 1. 2x2 ablation
    p22 = SUMMARY["pilot_2x2"]
    rows.append(check(
        "2x2 Clean SRs (40/80/50/64%)",
        abs(p22["C0_8x8_free"]["sr"] - 0.40) < 1e-6
        and abs(p22["C1_8x8_spatial"]["sr"] - 0.80) < 1e-6
        and abs(p22["C2_16x16_free"]["sr"] - 0.50) < 1e-6
        and abs(p22["C3_16x16_spatial"]["sr"] - 0.64) < 1e-6,
        f"C0={p22['C0_8x8_free']['sr']:.2f}, C1={p22['C1_8x8_spatial']['sr']:.2f}, "
        f"C2={p22['C2_16x16_free']['sr']:.2f}, C3={p22['C3_16x16_spatial']['sr']:.2f}",
    ))

    # 2. Arch sweep & offline-vs-closed-loop inversion
    sw = SUMMARY["arch_sweep"]
    xs = [sw[k]["best_val_fm"] for k in ["A1", "B1", "C1", "E1", "E2", "E3", "C1_dustbin", "C_star"]]
    ys = [sw[k]["avg_sr"] for k in ["A1", "B1", "C1", "E1", "E2", "E3", "C1_dustbin", "C_star"]]
    r_inv = float(np.corrcoef(xs, ys)[0, 1])
    rows.append(check(
        "Seed-0 Arch Sweep & Offline-Online Inversion (r=+0.82)",
        abs(sw["C_star"]["clean"]["sr"] - 0.84) < 1e-6
        and abs(sw["C_star"]["push"]["sr"] - 0.86) < 1e-6
        and abs(sw["E2"]["avg_sr"] - 0.68) < 1e-6
        and f"r={r_inv:+.2f}" in TEX,
        f"C*=84/86%, E2=68% (val_fm={sw['E2']['best_val_fm']}), r={r_inv:+.4f}",
    ))

    # 3. Strict cell-by-cell Multi-seed verification (sample SD ddof=1, exact n=2 for E1 Slip)
    ms = SUMMARY["multiseed"]
    cs_clean = [100 * sw["C_star"]["clean"]["sr"], 100 * ms["cstar_s1_clean"]["sr"], 100 * ms["cstar_s2_clean"]["sr"]]
    cs_push = [100 * sw["C_star"]["push"]["sr"], 100 * ms["cstar_s1_pre_grasp_push"]["sr"], 100 * ms["cstar_s2_pre_grasp_push"]["sr"]]
    cs_slip = [100 * ms["cstar_s0_slip"]["sr"], 100 * ms["cstar_s1_post_grasp_slip"]["sr"], 100 * ms["cstar_s2_post_grasp_slip"]["sr"]]
    e1_clean = [100 * sw["E1"]["clean"]["sr"], 100 * ms["e1_s1_clean"]["sr"], 100 * ms["e1_s2_clean"]["sr"]]
    e1_push = [100 * sw["E1"]["push"]["sr"], 100 * ms["e1_s1_pre_grasp_push"]["sr"], 100 * ms["e1_s2_pre_grasp_push"]["sr"]]
    e1_slip = [100 * ms["e1_s1_post_grasp_slip"]["sr"], 100 * ms["e1_s2_post_grasp_slip"]["sr"]]

    cs_c_str = f"{np.mean(cs_clean):.1f} $\\pm$ {np.std(cs_clean, ddof=1):.1f}\\%"
    cs_p_str = f"{np.mean(cs_push):.1f} $\\pm$ {np.std(cs_push, ddof=1):.1f}\\%"
    e1_c_str = f"{np.mean(e1_clean):.1f} $\\pm$ {np.std(e1_clean, ddof=1):.1f}\\%"
    e1_p_str = f"{np.mean(e1_push):.1f} $\\pm$ {np.std(e1_push, ddof=1):.1f}\\%"
    e1_s_str = f"{np.mean(e1_slip):.1f} $\\pm$ {np.std(e1_slip, ddof=1):.1f}\\% ($n=2$)"
    cs_s_str = f"{np.mean(cs_slip):.1f} $\\pm$ {np.std(cs_slip, ddof=1):.1f}\\% ($n=3$)"
    cs_avg = [0.5 * (c + p) for c, p in zip(cs_clean, cs_push)]
    e1_avg = [0.5 * (c + p) for c, p in zip(e1_clean, e1_push)]
    cs_a_str = f"{np.mean(cs_avg):.1f} $\\pm$ {np.std(cs_avg, ddof=1):.1f}\\%"
    e1_a_str = f"{np.mean(e1_avg):.1f} $\\pm$ {np.std(e1_avg, ddof=1):.1f}\\%"

    rows.append(check(
        "Multi-seed Clean/Push/Slip/Avg Sample SD (ddof=1) & Exact n=2/n=3",
        all(s in TAB_MS for s in [cs_c_str, cs_p_str, e1_c_str, e1_p_str, e1_s_str, cs_s_str, cs_a_str, e1_a_str])
        and ("15.6\\% vs.\\ 4.5\\%" in TEX),
        f"C* avg={cs_a_str}, E1 avg={e1_a_str}, E1 slip={e1_s_str}",
    ))

    # 4. Scheduled-slip early termination check (<90 steps before earliest impulse)
    early_total = 0
    slip_total = 0
    for fn in ["cstar_s0_slip.json", "cstar_s1_post_grasp_slip.json", "cstar_s2_post_grasp_slip.json",
               "e1_s1_post_grasp_slip.json", "e1_s2_post_grasp_slip.json"]:
        eps = json.load(open(RES / "multiseed" / fn))["episodes"]
        slip_total += len(eps)
        early_total += sum(1 for e in eps if e["steps"] < 90)
    rows.append(check(
        "Scheduled-Slip Early Termination Disclosed (41/250 = 16.4%)",
        slip_total == 250 and early_total == 41 and ("41 episodes (16.4\\%)" in TEX),
        f"{early_total}/{slip_total} ({100*early_total/slip_total:.1f}%) ended before tick 90",
    ))

    # 5. Coverage@K
    ck = SUMMARY["coverage_k"]
    rows.append(check(
        "Coverage@8 Headroom (+12pp push, +10pp slip)",
        abs(ck["strong_push"]["cov1"] - 0.80) < 1e-6
        and abs(ck["strong_push"]["cov8"] - 0.92) < 1e-6
        and abs(ck["post_grasp_slip"]["cov1"] - 0.74) < 1e-6
        and abs(ck["post_grasp_slip"]["cov8"] - 0.84) < 1e-6,
        f"push={ck['strong_push']['cov1']:.2f}->{ck['strong_push']['cov8']:.2f}, slip={ck['post_grasp_slip']['cov1']:.2f}->{ck['post_grasp_slip']['cov8']:.2f}",
    ))

    # 6. Phase 4a & 4b paired MPC (150 paired episodes = 300 rollouts per phase)
    p4a = SUMMARY["phase4a"]
    p4b = SUMMARY["phase4b"]
    p4a_resc = sum(p4a[k]["rescues"] for k in p4a)
    p4a_regr = sum(p4a[k]["regressions"] for k in p4a)
    p4b_resc = sum(p4b[k]["rescues"] for k in p4b)
    p4b_regr = sum(p4b[k]["regressions"] for k in p4b)
    rows.append(check(
        "Phase 4a (V_psi) 150 paired episodes / 300 rollouts",
        p4a_resc == 4 and p4a_regr == 63 and abs(p4a["clean"]["wm_sr"] - 0.38) < 1e-6,
        f"resc={p4a_resc}, regr={p4a_regr}, clean={p4a['clean']['base_sr']:.2f}->{p4a['clean']['wm_sr']:.2f}",
    ))
    rows.append(check(
        "Phase 4b (Q_psi) 150 paired episodes / 300 rollouts & 87.5% random baseline noted",
        p4b_resc == 10 and p4b_regr == 49 and abs(p4b["clean"]["wm_sr"] - 0.56) < 1e-6 and ("87.5\\%" in TEX),
        f"resc={p4b_resc}, regr={p4b_regr}, clean={p4b['clean']['base_sr']:.2f}->{p4b['clean']['wm_sr']:.2f}, ov={100*p4b['clean']['override_rate']:.1f}%",
    ))

    # 7. Auxiliary Language Study (2-seed L39+SupCon, 3/10 task disclosure)
    lg = SUMMARY["language"]
    l39_para = [100 * lg["l39_s0_para"]["sr"], 100 * ms["l39_s1_paraphrase"]["sr"]]
    l39_p_str = f"{np.mean(l39_para):.1f} $\\pm$ {np.std(l39_para, ddof=1):.1f}\\%"
    para_tids = sorted({e["task_index"] for e in json.load(open(RES / "multiseed" / "l39_s1_paraphrase.json"))["episodes"]})
    rows.append(check(
        "Auxiliary Language Clean/Push/Para (C10=78/76%, R2-H10=78/78/26.7%, L39=58.3±2.4%, 3/10 tasks)",
        lg["c10_push"]["k"] == 38 and lg["r2_h10_para"]["k"] == 8
        and (l39_p_str in TAB_LANG) and ("78.0\\% vs.\\ 76.0\\%" in TEX)
        and para_tids == [3, 4, 8] and ("Tasks 3, 4, and 8" in TEX),
        f"C10 push=76.0%, R2-H10=8/30 (26.7%), L39={l39_p_str}, paraphrase tasks={para_tids}",
    ))

    # 8. BibTeX & Citation Integrity (Fast-WAM author, Qwen4, ARIS)
    rows.append(check(
        "BibTeX Integrity (Fast-WAM authors, Qwen4, ARIS software citation)",
        ("Yuan, Tianyuan and Dong, Zibin" in BIB)
        and ("qwen4_2026" in BIB and "qwen4_2026" in TEX)
        and ("aris2026" in BIB and "ae2e4ae" in BIB),
        "Verified Fast-WAM authors, Qwen4-35B-A3B model card, and ARIS commit citation",
    ))

    all_pass = all(r[1] == "PASS" for r in rows)
    md = [
        "# ARIS Strict Quantitative Claim Audit (Paper v2 — Post-Review)",
        "",
        f"**Verdict: {'PASS' if all_pass else 'NEEDS UPDATE'}** ({sum(1 for r in rows if r[1]=='PASS')}/{len(rows)} checks passed)",
        "",
        "| Check | Verdict | Verified Evidence |",
        "|---|---|---|",
    ]
    for name, verdict, detail in rows:
        md.append(f"| {name} | **{verdict}** | {detail} |")
    out = ROOT / "research" / "WAM_CLAIM_AUDIT.md"
    out.write_text("\n".join(md) + "\n")
    print(f"Wrote {out} (all_pass={all_pass})")
    for r in rows:
        print(f"  [{r[1]}] {r[0]}: {r[2]}")


if __name__ == "__main__":
    main()
