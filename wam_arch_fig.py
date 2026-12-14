#!/usr/bin/env python3
"""Generate clean, spacious CVPR method architecture diagram (paper_v2/fig_arch.pdf)."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "paper_v2" / "fig_arch.pdf"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})


def box(ax, x, y, w, h, title, lines, fc="#eef5fa", ec="#1f5a8a", lw=1.15, tc="#0f172a"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(p)
    # Title clearly positioned in upper band, body clearly below
    ax.text(
        x + w / 2, y + h - 0.042, title,
        ha="center", va="top", fontsize=6.9, fontweight="bold", color=tc, zorder=4,
    )
    if lines:
        body = "\n".join(lines)
        ax.text(
            x + w / 2, y + (h - 0.105) / 2, body,
            ha="center", va="center", fontsize=6.4, color="#334155",
            linespacing=1.28, zorder=4,
        )


def arrow(ax, x1, y1, x2, y2, col="#334155", ls="-", rad=0.0):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=col, linestyle=ls, linewidth=1.15, zorder=5,
    )
    ax.add_patch(a)


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background stage containers
    z1 = FancyBboxPatch(
        (0.008, 0.03), 0.635, 0.94,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#f8fafc", edgecolor="#94a3b8", linewidth=0.9, linestyle="--", zorder=1,
    )
    ax.add_patch(z1)
    ax.text(0.022, 0.945, r"A. Fast Visuomotor Path $C^\star$ (~40 Hz, 24.2 ms P50)",
            fontsize=8.0, fontweight="bold", color="#1f5a8a", va="top")

    z2 = FancyBboxPatch(
        (0.665, 0.03), 0.327, 0.94,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#fff7ed", edgecolor="#fb923c", linewidth=0.9, linestyle="--", zorder=1,
    )
    ax.add_patch(z2)
    ax.text(0.678, 0.945, "B. Latent WM Audit & BoN",
            fontsize=8.0, fontweight="bold", color="#c2410c", va="top")

    # Column 1 (Inputs)
    box(ax, 0.022, 0.63, 0.165, 0.24, "Dual-View RGB",
        ["Agent + Wrist", r"Frozen DINOv3 ($8\times 8$)"], fc="#e0f2fe", ec="#0369a1")
    box(ax, 0.022, 0.34, 0.165, 0.22, "Proprioception",
        [r"16D EEF + $\Delta$EEF", "Canonical Encoder"], fc="#f1f5f9", ec="#475569")
    box(ax, 0.022, 0.06, 0.165, 0.21, "Language (Opt.)",
        ["Qwen4 L39 + SupCon", "Sparse Top-Layer"], fc="#f3e8ff", ec="#7e22ce")

    # Column 2 (Visual Frontend & Memory)
    box(ax, 0.222, 0.56, 0.202, 0.31, "Dustbin Corresp.",
        ["800 ms multi-scale", r"Sink logit $\gamma$ absorbs", "occlusion & clutter"], fc="#dcfce7", ec="#15803d")
    box(ax, 0.222, 0.18, 0.202, 0.31, "Spatial-Anchored",
        [r"32 slots ($4\times 4$ / cam)", "Disjoint local windows", r"+0.25$\cdot$EEF residual"], fc="#dcfce7", ec="#15803d")

    # Column 3 (Action Expert)
    box(ax, 0.458, 0.28, 0.172, 0.45, "Flow DiT Expert",
        ["8-layer Concat+LN", "Prefix-conditioned", "8 Euler steps", "16-step chunk"], fc="#dbeafe", ec="#1d4ed8")

    # Clean non-overlapping arrows in Stage A
    # RGB -> Dustbin
    arrow(ax, 0.187, 0.74, 0.225, 0.74, "#0369a1")
    # Dustbin -> Spatial-Anchored Memory
    arrow(ax, 0.322, 0.56, 0.322, 0.49, "#15803d")
    # Proprio -> Spatial-Anchored Memory
    arrow(ax, 0.187, 0.42, 0.225, 0.36, "#475569")
    # Spatial-Anchored Memory -> Flow DiT
    arrow(ax, 0.420, 0.36, 0.458, 0.46, "#15803d")
    # Proprio -> Flow DiT (routed cleanly through the gap between Dustbin and Memory at y=0.525!)
    ax.plot([0.187, 0.206, 0.206, 0.438, 0.438], [0.47, 0.47, 0.525, 0.525, 0.525],
            color="#475569", linestyle=":", linewidth=1.1, zorder=4)
    arrow(ax, 0.438, 0.525, 0.458, 0.525, "#475569", ls=":")
    # Language -> Flow DiT (routed cleanly BELOW Memory at y=0.115!)
    ax.plot([0.187, 0.438, 0.438], [0.115, 0.115, 0.34],
            color="#7e22ce", linestyle="--", linewidth=1.1, zorder=4)
    arrow(ax, 0.438, 0.34, 0.458, 0.34, "#7e22ce", ls="--")

    # Stage B (World Model & Post-Mortem)
    box(ax, 0.682, 0.59, 0.295, 0.28, r"Causal Latent WM $F_\phi$",
        ["18.5M AdaLN-Zero (4.35 ms)", "81.7% vis / 93.8% joint ID", r"Predicts $\Delta F_a, \Delta F_w, \Delta$EEF"],
        fc="#ffedd5", ec="#c2410c")
    box(ax, 0.682, 0.30, 0.295, 0.22, r"Test-Time Critics ($V_\psi / Q_\psi$)",
        [r"Goodhart hacking ($V_\psi$)", r"87% ov. ($\approx$87.5\% rand., $Q_\psi$)"],
        fc="#fee2e2", ec="#b91c1c")
    box(ax, 0.682, 0.06, 0.295, 0.17, r"Takeaway: Audit Critics",
        ["Skip uncalibrated 5 Hz BoN"],
        fc="#ecfdf5", ec="#047857")

    # Stage A -> Stage B arrow
    arrow(ax, 0.630, 0.60, 0.682, 0.70, "#c2410c", ls="--")
    ax.text(0.654, 0.735, r"$K{=}8$", fontsize=6.5, color="#c2410c", ha="center", fontweight="bold")
    # WM -> Critics -> Takeaway
    arrow(ax, 0.830, 0.59, 0.830, 0.52, "#b91c1c")
    arrow(ax, 0.830, 0.30, 0.830, 0.23, "#047857", ls=":")

    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
