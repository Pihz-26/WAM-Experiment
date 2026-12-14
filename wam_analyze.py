#!/usr/bin/env python3
"""Aggregate and verify all WAM closed-loop JSON results and training logs."""
from __future__ import annotations

import glob
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
RES = ROOT / "wam_results"
LOGS = ROOT / "wam_logs"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_eval_json(path: Path) -> dict[str, Any]:
    d = json.load(open(path))
    eps = d.get("episodes", d.get("rows", []))
    n = len(eps) if eps else int(d.get("n_episodes", 0))
    if eps and isinstance(eps[0], dict):
        if "success" in eps[0]:
            k = sum(1 for e in eps if e["success"])
        elif "succ" in eps[0]:
            k = sum(1 for e in eps if e["succ"])
        else:
            k = round(float(d.get("success_rate", d.get("sr", 0.0))) * n)
    else:
        k = round(float(d.get("success_rate", d.get("sr", 0.0))) * n)
    sr = k / n if n else float(d.get("success_rate", d.get("sr", 0.0)))
    per_task = {}
    if eps and isinstance(eps[0], dict) and ("task_index" in eps[0] or "task_id" in eps[0] or "tid" in eps[0]):
        by_t: dict[int, list[int]] = {}
        for e in eps:
            tid = int(e.get("task_index", e.get("task_id", e.get("tid"))))
            ok = int(bool(e.get("success", e.get("succ", 0))))
            by_t.setdefault(tid, []).append(ok)
        per_task = {str(t): {"k": sum(v), "n": len(v), "sr": sum(v) / len(v)} for t, v in sorted(by_t.items())}
    return {
        "file": str(path.relative_to(ROOT)),
        "k": k,
        "n": n,
        "sr": sr,
        "ci95": wilson_ci(k, n),
        "p50_ms": d.get("p50_ms"),
        "p95_ms": d.get("p95_ms"),
        "per_task": per_task,
    }


def load_phase4(folder: Path) -> dict[str, Any]:
    out = {}
    for cond in ["clean", "strong_push", "post_grasp_slip"]:
        rows = []
        for f in sorted(folder.glob(f"{cond}_shard*.json")):
            rows.extend(json.load(open(f))["rows"])
        if not rows:
            continue
        n = len(rows)
        b_ok = sum(1 for r in rows if r["base_succ"])
        w_ok = sum(1 for r in rows if r["wm_succ"])
        resc = sum(1 for r in rows if (not r["base_succ"]) and r["wm_succ"])
        regr = sum(1 for r in rows if r["base_succ"] and (not r["wm_succ"]))
        tot_rep = sum(r.get("replans", 0) for r in rows)
        tot_ov = sum(r.get("overrides", 0) for r in rows)
        tot_geo = sum(r.get("geo_overrides", 0) for r in rows)
        b_lat = [r["base_lat_p50"] for r in rows if "base_lat_p50" in r]
        w_lat = [r["wm_lat_p50"] for r in rows if "wm_lat_p50" in r]
        w_lat95 = [r["wm_lat_p95"] for r in rows if "wm_lat_p95" in r]
        out[cond] = {
            "n": n,
            "base_k": b_ok,
            "base_sr": b_ok / n,
            "wm_k": w_ok,
            "wm_sr": w_ok / n,
            "delta_pp": 100.0 * (w_ok - b_ok) / n,
            "rescues": resc,
            "regressions": regr,
            "override_rate": tot_ov / tot_rep if tot_rep else 0.0,
            "geo_override_rate": tot_geo / tot_rep if tot_rep else 0.0,
            "base_p50_ms": float(np.median(b_lat)) if b_lat else None,
            "wm_p50_ms": float(np.median(w_lat)) if w_lat else None,
            "wm_p95_ms": float(np.median(w_lat95)) if w_lat95 else None,
        }
    return out


def load_coverage_k(folder: Path) -> dict[str, Any]:
    out = {}
    for cond, pat in [("strong_push", "p1_push_*.json"), ("post_grasp_slip", "p1_slip_*.json")]:
        eps = []
        for f in sorted(folder.glob(pat)):
            eps.extend(json.load(open(f))["episodes"])
        if not eps:
            continue
        n = len(eps)
        c1 = sum(1 for e in eps if e["cov1"])
        c4 = sum(1 for e in eps if e["cov4"])
        c8 = sum(1 for e in eps if e["cov8"])
        out[cond] = {
            "n": n,
            "cov1_k": c1, "cov1": c1 / n,
            "cov4_k": c4, "cov4": c4 / n,
            "cov8_k": c8, "cov8": c8 / n,
            "headroom_pp": 100.0 * (c8 - c1) / n,
        }
    return out


def parse_val_fm(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {}
    txt = log_path.read_text(errors="ignore")
    mp = re.search(r"Trainable params:\s*(?:total=)?([0-9.]+)M", txt)
    md = re.search(r"best_val_fm=([0-9.]+)", txt)
    return {
        "params_M": float(mp.group(1)) if mp else None,
        "best_val_fm": float(md.group(1)) if md else None,
    }


def main() -> None:
    summary: dict[str, Any] = {}

    # 1. 2x2 ablation
    summary["pilot_2x2"] = {}
    for name, fn, log_fn in [
        ("C0_8x8_free", "pilot_2x2/C0_8x8_free.json", "pilot_goal_v3/arm_C_ep30_lr1e4.log"),
        ("C1_8x8_spatial", "pilot_2x2/C1_8x8_spatial.json", "pilot_2x2/C1_8x8_spatial.log"),
        ("C2_16x16_free", "pilot_2x2/C2_16x16_free.json", "pilot_2x2/C2_16x16_free.log"),
        ("C3_16x16_spatial", "pilot_2x2/C3_16x16_spatial.json", "pilot_2x2/C3_16x16_spatial.log"),
    ]:
        p = RES / fn
        if p.exists():
            entry = load_eval_json(p)
            entry.update(parse_val_fm(LOGS / log_fn))
            summary["pilot_2x2"][name] = entry

    # 2. Arch & Dustbin sweep (seed 0)
    summary["arch_sweep"] = {}
    sweep_specs = [
        ("A1", "pilot_arch/clean_A1.json", "pilot_arch/pre_grasp_push_A1.json", "pilot_arch/A1_current_only.log"),
        ("B1", "pilot_arch/clean_B1.json", "pilot_arch/pre_grasp_push_B1.json", "pilot_arch/B1_direct_diff.log"),
        ("C1", "pilot_arch/clean_C1.json", "pilot_arch/pre_grasp_push_C1.json", "pilot_2x2/C1_8x8_spatial.log"),
        ("E1", "pilot_arch/clean_E1.json", "pilot_arch/pre_grasp_push_E1.json", "pilot_arch/E1_multiscale_800ms.log"),
        ("E2", "pilot_arch/clean_E2.json", "pilot_arch/pre_grasp_push_E2.json", "pilot_arch/E2_adaln.log"),
        ("E3", "pilot_arch/clean_E3.json", "pilot_arch/pre_grasp_push_E3.json", "pilot_arch/E3_alt_ca.log"),
        ("C1_dustbin", "pilot_dustbin/clean_C1_dustbin_300ms.json", "pilot_dustbin/pre_grasp_push_C1_dustbin_300ms.json", "pilot_dustbin/C1_dustbin_300ms.log"),
        ("C_star", "pilot_dustbin/clean_E1_dustbin_800ms.json", "pilot_dustbin/pre_grasp_push_E1_dustbin_800ms.json", "pilot_dustbin/E1_dustbin_800ms.log"),
    ]
    for name, c_fn, p_fn, l_fn in sweep_specs:
        entry = parse_val_fm(LOGS / l_fn)
        entry["clean"] = load_eval_json(RES / c_fn)
        entry["push"] = load_eval_json(RES / p_fn)
        entry["avg_sr"] = 0.5 * (entry["clean"]["sr"] + entry["push"]["sr"])
        summary["arch_sweep"][name] = entry

    # 3. Multi-seed results (if synced)
    ms_dir = RES / "multiseed"
    summary["multiseed"] = {}
    if ms_dir.exists():
        for f in sorted(ms_dir.glob("*.json")):
            summary["multiseed"][f.stem] = load_eval_json(f)

    # 4. Language / paraphrase
    summary["language"] = {}
    for key, fn in [
        ("c10_clean", "pilot_r2/c10_rand_clean.json"),
        ("c10_push", "pilot_r2/c10_rand_pre_grasp_push.json"),
        ("r2_h10_clean", "pilot_r2/r2_h10_clean.json"),
        ("r2_h10_push", "pilot_r2/r2_h10_pre_grasp_push.json"),
        ("r2_h10_para", "pilot_r2/r2_h10_paraphrase.json"),
        ("l39_s0_clean", "pilot_l39_para/clean.json"),
        ("l39_s0_push", "pilot_l39_para/pre_grasp_push.json"),
        ("l39_s0_para", "pilot_l39_para/paraphrase.json"),
    ]:
        p = RES / fn
        if p.exists():
            summary["language"][key] = load_eval_json(p)

    # 5. WM Suite
    summary["coverage_k"] = load_coverage_k(RES / "wm_suite")
    summary["phase4a"] = load_phase4(RES / "wm_phase4")
    summary["phase4b"] = load_phase4(RES / "wm_phase4b")

    out_path = RES / "verified_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")

    # Compact console report
    print("\n--- ARCH SWEEP (seed 0) ---")
    for k, v in summary["arch_sweep"].items():
        print(f"  {k:12s} | params={v.get('params_M')}M | val_fm={v.get('best_val_fm')} | clean={100*v['clean']['sr']:.1f}% | push={100*v['push']['sr']:.1f}% | avg={100*v['avg_sr']:.1f}% | p50={v['clean']['p50_ms']}ms")
    print("\n--- COVERAGE@K ---")
    for k, v in summary["coverage_k"].items():
        print(f"  {k:16s} | cov1={100*v['cov1']:.1f}% cov4={100*v['cov4']:.1f}% cov8={100*v['cov8']:.1f}% (+{v['headroom_pp']:.1f}pp)")
    print("\n--- PHASE 4a (V_psi) ---")
    for k, v in summary["phase4a"].items():
        print(f"  {k:16s} | base={100*v['base_sr']:.1f}% -> wm={100*v['wm_sr']:.1f}% ({v['delta_pp']:+.1f}pp) | resc={v['rescues']} regr={v['regressions']} | geo_ov={100*v['geo_override_rate']:.1f}%")
    print("\n--- PHASE 4b (Q_psi + B=8) ---")
    for k, v in summary["phase4b"].items():
        print(f"  {k:16s} | base={100*v['base_sr']:.1f}% -> wm={100*v['wm_sr']:.1f}% ({v['delta_pp']:+.1f}pp) | resc={v['rescues']} regr={v['regressions']} | ov={100*v['override_rate']:.1f}% | p50={v['wm_p50_ms']:.1f}ms")
    print("\n--- LANGUAGE ---")
    for k, v in summary["language"].items():
        print(f"  {k:16s} | {v['k']}/{v['n']} ({100*v['sr']:.1f}%) | p50={v['p50_ms']}")


if __name__ == "__main__":
    main()
