# Archived Experimental Record: LIBERO-Goal Closed-Loop Runs & Qwen4 Cosine Probe

> **Purpose**: Sanitized archival record of completed LIBERO-Goal experimental runs and the frozen `Qwen4-35B-A3B` cosine similarity probe referenced in Appendix B of `paper_v2/main.tex`. Internal hostnames, credentials, and unpublished future research notes are excluded.

## 1. Evaluation Discipline
- Images rotated 180 degrees (`[::-1, ::-1]`) with ImageNet normalization; clean `libero_goal/{task}.bddl` + `.pruned_init`; gripper threshold `>= 0.5 -> -1.0`; 1-tick velocity; 10 Hz 9-frame ring buffer; fixed per-episode PyTorch RNG; `FlowActionExpert` stabilized with `cond_norm = nn.LayerNorm(768)`, `lr = 1e-4`, and `--fp32-master`.
- Zero simulator GT leakage: no object 3D pose or `official_success` used in training, scoring, or inference.

## 2. Qwen4-35B-A3B Frozen Cosine Similarity Inversion Probe
- Architecture verified: 40 layers = 10 interleaved blocks of `3 x Gated DeltaNet + 1 x QSA (Softmax Attention)` at layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`, with 4-way Hyper-Connections (`4 x 2048 = 8192`).
- Across all 10 frozen QSA layers, cosine similarity exhibits a negative synonym margin:
  - Cross-task pair: `cos("put bowl on plate", "put bowl on stove") = 0.9839`
  - Same-task paraphrase pair: `cos("put bowl on plate", "move bowl onto plate") = 0.9633`
  - Margin: `Delta = 0.9633 - 0.9839 = -0.0206`

## 3. Summary of Completed Seed-0 Runs (Verified Against Raw JSONs in `wam_results/`)
- `2x2` Spatial-Resolution Ablation: `C0 (8x8 free) = 40.0%`, `C1 (8x8 spatial) = 80.0%`, `C2 (16x16 free) = 50.0%`, `C3 (16x16 spatial) = 64.0%`.
- `8-Architecture` Sweep (Clean / Push): `A1 = 72/72%`, `B1 = 74/80%`, `C1 = 80/76%`, `E1 = 72/78%`, `E2 (AdaLN-Zero, val_fm=0.2576) = 68/68%`, `E3 (Alt-CA, val_fm=0.2598) = 70/74%`, `C1+Dustbin = 72/78%`, `C* (E1+Dustbin, val_fm=0.2714) = 84/86%` (24.2 ms P50).
- Language Conditioning: `C10 = 78% Clean / 76% Push`, `R2-H10 = 78% Clean / 78% Push / 26.7% Paraphrase (8/30)`, `C*+L39+SupCon (seed 0) = 72% Clean / 68% Push / 56.7% Paraphrase (17/30, 31.5 ms)`.
