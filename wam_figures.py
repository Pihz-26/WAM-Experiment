#!/usr/bin/env python3
"""Generate publication-quality CVPR 2026 vector PDF figures from verified WAM results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SUMMARY = json.loads((ROOT / "wam_results" / "verified_summary.json").read_text())
OUT = ROOT / "paper_v2"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1f5a8a"
C_TEAL = "#1b8a7a"
C_ORANGE = "#d96b27"
C_RED = "#c0392b"
C_GRAY = "#6c7a89"
C_PURPLE = "#6c4f9b"


def fig1_inversion_and_overview() -> None:
    """Fig 1 (Hero): (a) Offline val_fm vs Closed-Loop SR inversion; (b) Headroom vs Best-of-N collapse."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), constrained_layout=True)

    # Panel (a): Offline val_fm vs Closed-Loop Avg SR
    ax = axes[0]
    sweep = SUMMARY["arch_sweep"]
    labels = {
        "A1": ("A1 (Curr)", (-18, -12), C_GRAY),
        "B1": ("B1 (Diff)", (-22, 6), C_GRAY),
        "C1": ("C1 (300ms)", (-32, 6), C_BLUE),
        "E1": ("E1 (800ms)", (-20, -13), C_BLUE),
        "E2": ("E2 (AdaLN, 181M)", (6, -3), C_RED),
        "E3": ("E3 (Alt-CA)", (6, -3), C_ORANGE),
        "C1_dustbin": ("C1+Dust", (-22, -13), C_PURPLE),
        "C_star": (r"$C^\star$ (Ours, 800ms+Dust)", (-95, -2), C_TEAL),
    }
    xs, ys = [], []
    for k, (lbl, offset, col) in labels.items():
        x = sweep[k]["best_val_fm"]
        y = 100.0 * sweep[k]["avg_sr"]
        xs.append(x)
        ys.append(y)
        sz = 90 if k == "C_star" else (65 if k == "E2" else 42)
        mk = "*" if k == "C_star" else ("X" if k == "E2" else "o")
        ax.scatter(x, y, s=sz, color=col, marker=mk, zorder=5, edgecolor="white", linewidth=0.6)
        ax.annotate(lbl, (x, y), xytext=offset, textcoords="offset points",
                    fontsize=7.0, fontweight="bold" if k in ("C_star", "E2") else "normal",
                    color=col)

    z = np.polyfit(xs, ys, 1)
    xline = np.linspace(min(xs) - 0.001, max(xs) + 0.001, 50)
    r = np.corrcoef(xs, ys)[0, 1]
    ax.plot(xline, np.polyval(z, xline), color=C_GRAY, linestyle=":", linewidth=1.2, alpha=0.85,
            label=f"Linear trend ($r={r:+.2f}$)")
    ax.set_xlabel(r"Offline Validation Flow-Matching Loss ($\downarrow$)")
    ax.set_ylabel(r"Closed-Loop Avg SR (%) ($\uparrow$)")
    ax.set_title("(a) Offline Loss vs. Closed-Loop Inversion")
    ax.set_ylim(64, 88.5)
    ax.set_xlim(0.256, 0.2735)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9)

    # Panel (b): Coverage@8 Headroom vs Phase 4a/4b Best-of-N Collapse
    ax = axes[1]
    conds = ["Clean", "Strong Push", "Post-Grasp Slip"]
    keys = ["clean", "strong_push", "post_grasp_slip"]
    x = np.arange(len(conds))
    w = 0.20

    base_p4b = [100 * SUMMARY["phase4b"][k]["base_sr"] for k in keys]
    p4a = [100 * SUMMARY["phase4a"][k]["wm_sr"] for k in keys]
    p4b = [100 * SUMMARY["phase4b"][k]["wm_sr"] for k in keys]
    cov8 = [np.nan, 100 * SUMMARY["coverage_k"]["strong_push"]["cov8"],
            100 * SUMMARY["coverage_k"]["post_grasp_slip"]["cov8"]]

    ax.bar(x - 1.5 * w, base_p4b, w, label=r"$C^\star$ Single-Shot (24 ms)", color=C_TEAL)
    ax.bar(x - 0.5 * w, p4b, w, label=r"WM + $Q_\psi$ BoN (30.5 ms)", color=C_ORANGE)
    ax.bar(x + 0.5 * w, p4a, w, label=r"WM + $V_\psi$ BoN", color=C_RED)
    for i in [1, 2]:
        ax.bar(x[i] + 1.5 * w, cov8[i], w, color=C_BLUE, alpha=0.88,
               label="Oracle Cov@8 Ceiling" if i == 1 else None, hatch="//", edgecolor="white")
        ax.text(x[i] + 1.5 * w, cov8[i] + 1.5, f"{cov8[i]:.0f}%", ha="center", va="bottom",
                fontsize=6.7, color=C_BLUE, fontweight="bold")

    for i in range(len(conds)):
        ax.text(x[i] - 1.5 * w, base_p4b[i] + 1.5, f"{base_p4b[i]:.0f}%", ha="center", va="bottom",
                fontsize=6.7, color=C_TEAL, fontweight="bold")
        ax.text(x[i] - 0.5 * w, p4b[i] + 1.5, f"{p4b[i]:.0f}%", ha="center", va="bottom",
                fontsize=6.7, color=C_ORANGE)
        ax.text(x[i] + 0.5 * w, p4a[i] + 1.5, f"{p4a[i]:.0f}%", ha="center", va="bottom",
                fontsize=6.7, color=C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("(b) Proposal Headroom vs. Test-Time Best-of-N")
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4)

    fig.savefig(OUT / "fig_overview.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_collapse_probe() -> None:
    """Fig 2: Live representation probe diagnosing Free-Perceiver slot collapse vs Spatial-Anchored."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), constrained_layout=True)

    configs = ["C0\n(8, F)", "C1\n(8, A)", "C2\n(16, F)", "C3\n(16, A)"]
    colors = [C_RED, C_TEAL, C_ORANGE, C_BLUE]

    sr = [100 * SUMMARY["pilot_2x2"][k]["sr"] for k in ["C0_8x8_free", "C1_8x8_spatial", "C2_16x16_free", "C3_16x16_spatial"]]
    axes[0].bar(configs, sr, color=colors, width=0.56)
    for i, v in enumerate(sr):
        axes[0].text(i, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    axes[0].set_ylim(0, 96)
    axes[0].set_ylabel("Clean Success Rate (%)")
    axes[0].set_title(r"(a) $2\times 2$ Closed-Loop SR")

    rel_rms = [0.1399, 0.8608, 0.1055, 0.8842]
    axes[1].bar(configs, rel_rms, color=colors, width=0.56)
    for i, v in enumerate(rel_rms):
        axes[1].text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    axes[1].set_ylim(0, 1.06)
    axes[1].set_ylabel("Centered Slot Rel. RMS")
    axes[1].set_title("(b) Memory Slot Diversity")

    x = np.arange(4)
    w = 0.35
    slot_mean = [0.00383, 0.35019, 0.00318, 0.27348]
    swap_agent = [0.02089, 0.05211, 0.00546, 0.05593]
    axes[2].bar(x - w / 2, slot_mean, w, label="Slot-Mean Ablation", color=C_BLUE)
    axes[2].bar(x + w / 2, swap_agent, w, label="3rd-Person Swap", color=C_ORANGE)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["C0", "C1", "C2", "C3"])
    axes[2].set_ylabel("Action RMS Delta")
    axes[2].set_title("(c) Causal Slot & View Usage")
    axes[2].annotate("91×", xy=(1 - w / 2, 0.35), xytext=(0.05, 0.30),
                     arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
                     fontsize=7.4, fontweight="bold", color=C_BLUE)
    axes[2].set_ylim(0, 0.49)
    axes[2].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.5)

    fig.savefig(OUT / "fig_collapse_probe.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_wm_postmortem() -> None:
    """Fig 3: Action-causal latent WM audit + Goodhart 5-second probe + Paired Rescue/Regression."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), constrained_layout=True)

    cats = ["Real\nAct.", "Shuf.\nAct.", "Zero\nAct.", "Ident.\nCopy"]
    vis_mse = [0.02322, 0.03703, 0.02957, 0.03064]
    hot_mse = [0.03768, 0.05969, 0.05973, 0.06299]
    x = np.arange(len(cats))
    w = 0.36
    axes[0].bar(x - w / 2, vis_mse, w, label="All-Patch MSE", color=C_BLUE)
    axes[0].bar(x + w / 2, hot_mse, w, label="Top-20% Motion MSE", color=C_ORANGE)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=7.2)
    axes[0].set_ylabel(r"DINOv3 Latent MSE ($\downarrow$)")
    axes[0].set_title(r"(a) $F_\phi$ Causal Audit (81.7% ID)")
    axes[0].set_ylim(0, 0.082)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4)

    branches = ["k0\nNom.", "k1\nXY", "k2\nZ+G", "k3\nRand."]
    true_mu = [0.6137, 0.6173, 0.6400, 0.7267]
    wm_mu = [0.6100, 0.6144, 0.6458, 0.7183]
    xb = np.arange(len(branches))
    axes[1].bar(xb - w / 2, true_mu, w, label="True MuJoCo", color=C_TEAL)
    axes[1].bar(xb + w / 2, wm_mu, w, label=r"$F_\phi$ Predicted", color=C_PURPLE)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(branches, fontsize=7.2)
    axes[1].set_ylim(0.55, 0.82)
    axes[1].set_ylabel(r"Mean Progress Score $V_\psi$")
    axes[1].set_title("(b) Goodhart Value Hacking")
    axes[1].annotate("k3 wins 57%\n(even on GT!)", xy=(3 - w / 2, 0.730), xytext=(2.48, 0.768),
                     ha="center",
                     arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
                     fontsize=6.3, fontweight="bold", color=C_RED)
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.0)

    p4a_resc = sum(SUMMARY["phase4a"][k]["rescues"] for k in ["clean", "strong_push", "post_grasp_slip"])
    p4a_regr = sum(SUMMARY["phase4a"][k]["regressions"] for k in ["clean", "strong_push", "post_grasp_slip"])
    p4b_resc = sum(SUMMARY["phase4b"][k]["rescues"] for k in ["clean", "strong_push", "post_grasp_slip"])
    p4b_regr = sum(SUMMARY["phase4b"][k]["regressions"] for k in ["clean", "strong_push", "post_grasp_slip"])

    modes = [r"Phase 4a" "\n" r"($V_\psi$ + Geo)", r"Phase 4b" "\n" r"($Q_\psi$ + $B{=}8$)"]
    xm = np.arange(2)
    axes[2].bar(xm - w / 2, [p4a_resc, p4b_resc], w, label=r"Rescues ($0\to 1$)", color=C_TEAL)
    axes[2].bar(xm + w / 2, [p4a_regr, p4b_regr], w, label=r"Regressions ($1\to 0$)", color=C_RED)
    for i, (r1, r2) in enumerate([(p4a_resc, p4a_regr), (p4b_resc, p4b_regr)]):
        axes[2].text(i - w / 2, r1 + 1.8, str(r1), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)
        axes[2].text(i + w / 2, r2 + 1.8, str(r2), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_RED)
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(modes)
    axes[2].set_ylim(0, 88)
    axes[2].set_ylabel("Paired Episodes (out of 150)")
    axes[2].set_title("(c) Rescues vs. Regressions")
    axes[2].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4)

    fig.savefig(OUT / "fig_wm_postmortem.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_language_drift() -> None:
    """Fig 4: VLM Language Conditioning & Paraphrase Drift."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.50), constrained_layout=True)

    lang = SUMMARY["language"]
    ms = SUMMARY.get("multiseed", {})

    l39_clean = [100 * lang["l39_s0_clean"]["sr"]]
    l39_push = [100 * lang["l39_s0_push"]["sr"]]
    l39_para = [100 * lang["l39_s0_para"]["sr"]]
    if "l39_s1_clean" in ms:
        l39_clean.append(100 * ms["l39_s1_clean"]["sr"])
    if "l39_s1_push" in ms:
        l39_push.append(100 * ms["l39_s1_push"]["sr"])
    if "l39_s1_paraphrase" in ms:
        l39_para.append(100 * ms["l39_s1_paraphrase"]["sr"])

    cats = ["Clean\n(50 eps)", "Push\n(50 eps)", "Paraphrase\n(30 eps)"]
    x = np.arange(len(cats))
    w = 0.25

    c10_vals = [100 * lang["c10_clean"]["sr"], 100 * lang["c10_push"]["sr"], 0.0]
    r2_vals = [100 * lang["r2_h10_clean"]["sr"], 100 * lang["r2_h10_push"]["sr"], 100 * lang["r2_h10_para"]["sr"]]
    l39_vals = [float(np.mean(l39_clean)), float(np.mean(l39_push)), float(np.mean(l39_para))]

    axes[0].bar(x[:2] - w, c10_vals[:2], w, label="C10 (Task ID)", color=C_GRAY)
    axes[0].bar(x, r2_vals, w, label="R2-H10 (10-Layer)", color=C_RED)
    axes[0].bar(x + w, l39_vals, w, label=r"$C^\star$+L39+SupCon", color=C_TEAL)

    for i in range(3):
        axes[0].text(x[i], r2_vals[i] + 2.2, f"{r2_vals[i]:.0f}%", ha="center", va="bottom",
                     fontsize=6.5, color=C_RED)
        axes[0].text(x[i] + w + 0.04, l39_vals[i] + 2.2, f"{l39_vals[i]:.1f}%", ha="center", va="bottom",
                     fontsize=6.5, color=C_TEAL, fontweight="bold")
    axes[0].text(x[2] - w, 3.0, "N/A", ha="center", va="bottom", fontsize=6.6, color=C_GRAY)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylim(0, 118)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Closed-Loop Success Rate (%)")
    axes[0].set_title("(a) Dense vs. Sparse VLM Conditioning")
    axes[0].legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.0, columnspacing=0.8)

    bars = ["Different Task\n(bowl→plate vs. stove)", "Same Task Paraphrase\n(put vs. move bowl)"]
    cos_vals = [0.9839, 0.9633]
    axes[1].barh(bars, cos_vals, color=[C_RED, C_BLUE], height=0.42)
    for i, v in enumerate(cos_vals):
        axes[1].text(v + 0.0012, i, f"{v:.4f}", va="center", ha="left", fontsize=7.6, fontweight="bold")
    axes[1].set_xlim(0.94, 0.998)
    axes[1].set_xlabel("Frozen Qwen4-35B-A3B QSA Cosine Similarity")
    axes[1].set_title(r"(b) Negative Synonym Margin ($\Delta = -0.0206$)")
    axes[1].invert_yaxis()

    fig.savefig(OUT / "fig_language_drift.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig1_inversion_and_overview()
    fig2_collapse_probe()
    fig3_wm_postmortem()
    fig4_language_drift()
    print("Generated all 4 clean vector PDF figures in paper_v2/")


if __name__ == "__main__":
    main()
