# Experiment Tracker

## Active Track — V2: Closed-Loop Audit of World-Action Manipulation (LIBERO-Goal, 10 Tasks)

| Run ID | Block | Description | Key Outcome | Status |
|---|---|---|---|---|
| `V2-B1` | 2x2 Ablation | `C0/C1/C2/C3` (`8x8`/`16x16` × Free/Anchored) + `probes.log` | Anchored $8\times 8$ doubles Clean SR (`40% -> 80%`), slot sensitivity $91.4\times$ | DONE |
| `V2-B2a` | 8-Arch Sweep | `A1, B1, C1, E1, E2(AdaLN), E3(Alt-CA), C1+D, C*` (seed 0) | Offline-online inversion $r=+0.82$ (`E2` lowest `val_fm=0.2576` yet 68% SR; `C*` 85%) | DONE |
| `V2-B2b` | Multi-Seed Audit | `C*` (seeds 0,1,2) vs `E1` (seeds 0,1,2; Slip $n=2$) on Clean/Sched.Push/Sched.Slip | Clean/Push avg tied (`70.7%` vs `70.3%`); exposes seed-level decoupling (`val_fm` 0.2709 vs 0.2714 $\to$ 52% vs 84%) | DONE |
| `V2-B3a` | Coverage@K | `C*` $K=8$ oracle headroom on `strong_push` & `post_grasp_slip` | `+12.0 pp` (`80->92%`) and `+10.0 pp` (`74->84%`) | DONE |
| `V2-B3b` | Latent WM $F_\phi$ | 18.5M AdaLN-Zero on 950 train / 223 val fork groups (4,692 trans.) | 81.7% vis / 93.8% joint 4-way ID, $r=0.875$, 4.35 ms P50 | DONE |
| `V2-B3c` | 5 Hz Best-of-N MPC | Phase 4a ($V_\psi$, 150 pairs) & Phase 4b ($Q_\psi$, 150 pairs) | 4a: 4 resc / 63 regr (Goodhart: $k_3$ wins 57% on GT); 4b: 10 resc / 49 regr (86.1–87.1% ov., $\approx 87.5\%$ rand.) | DONE |
| `V2-B4` | Auxiliary Language | `C10`, `R2-H10`, `C*+L39+SupCon` (2 seeds) on Clean/Push/Paraphrase (3/10 tasks) | `R2-H10` 26.7% vs `L39+SupCon` 58.3 ± 2.4% (sample SD), 32.3 ms P50 | DONE |
| `V2-REV1` | Cross-Model Review | Independent Codex (`gpt-6.3-astra low`) review (`CODEX_REVIEW_V2.md`) | Identified 6 P0/P1 issues; all resolved in `REVIEW_CHANGES_V2.md` | DONE |

---

## Archived Track — V1: Single-Task DreamWAM Probe (`After the Bottle Slips`)

| Run | Question | Status | Outcome |
|---|---|---|---|
| R0 | Paired DreamWAM handoff (25 cabinet resets) | DONE | Image diff 0.355 vs state 0.138; 0/25 bottles rose 5 cm |
| R1 | On-policy replanning from reset (25 pairs) | DONE | 24/25 nominal vs 8/25 perturbed; 7/20 low bottles recovered |
| R2 | Scripted retry monitors (cabinet + rack transfer) | DONE | Aperture 2 mm matches wrist classifier; fails transfer to DreamWAM |
