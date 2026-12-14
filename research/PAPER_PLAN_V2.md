# ARIS Paper Plan v2 (CVPR 2026, 8-Page Main Body + References + Appendix)

## Title
**Anchored Flow Control and the Test-Time Planning Bottleneck in World-Action Manipulation**

## One-Sentence Contribution
We diagnose why high-frequency visuomotor flow policies collapse under free visual compression and dense VLM conditioning—introducing a 40 Hz spatially anchored dustbin-correspondence policy (`C*`, 84–86% LIBERO-Goal SR)—and prove via a causal latent world model (`F_phi`, 81.7% vision-only counterfactual action ID, 4.35 ms) that high-frequency test-time Best-of-N planning fails not from dynamics error, but from Goodhart value hacking and winner's-curse mode chattering.

## Section-by-Section Architecture (Target: 8.0 pages main body, CVPR 2026 two-column)

1. **Abstract (~200 words)**
   - Problem: Real-time visuomotor policies and latent world models face three coupled failure modes—visual memory collapse, test-time planning overoptimization, and language paraphrase drift.
   - Method & Core Findings: `C*` (spatial-anchored 4x4+4x4 dual-view DINOv3 memory + 800 ms correspondence change + learnable dustbin sink logit, ~40 Hz, 24.2 ms P50) + multi-seed verification across clean, `pre_grasp_push`, and `post_grasp_slip` on all 10 LIBERO-Goal tasks (zero simulator GT leakage).
   - World-Model Diagnostic: `Coverage@8` (+10–12 pp headroom), 18.5M `F_phi` (81.7% vision-only / 93.8% joint 4-way counterfactual ID, `r=0.875`, 4.35 ms), yet 300-episode closed-loop Best-of-N MPC drops `-36 to -42 pp` (`V_psi`, Goodhart value hacking: random actions win 57% even on true MuJoCo futures) and `-20 to -32 pp` (`Q_psi`, 87% override rate winner's-curse chattering).
   - Language Interface: Frozen `Qwen4-35B-A3B` negative synonym margin (`0.9839 > 0.9633`), dense 10-layer `R2-H10` collapse (`78% -> 26.7%`), sparse `L39 + SupCon` recovery (`56.7%`, 31.5 ms).

2. **Section 1: Introduction (~1.1 pages)**
   - Teaser Figure 1 (`fig_overview.pdf`): 3-panel hero figure showing (a) `C*` spatial-anchored dustbin architecture (~40 Hz), (b) offline-loss vs. closed-loop inversion & 3-seed SR, (c) causal latent WM accuracy vs. closed-loop Best-of-N collapse (Goodhart + Winner's Curse).
   - 3 sharp, falsifiable research questions + bulleted contributions bound strictly to verified evidence.

3. **Section 2: Related Work (~0.8 pages, ~28–32 verified citations)**
   - Visuomotor Flow/Diffusion Policies & Action Chunking (ACT, Diffusion Policy, Flow Matching, DiT, Octo, OpenVLA, pi0, RTC).
   - Visual Token Compression, Spatial Grounding & Attention Sinks (DINOv2, DINOv3, Perceiver IO, Slot Attention, ViT Registers, SuperGlue Dustbin, StreamingLLM Attention Sinks).
   - World Action Models & Test-Time Planning Overoptimization (DreamerV3, TD-MPC2, V-JEPA 2-AC, DreamWAM, Fast-WAM, CheckVLA, SAFE, FLARE, Goodhart / Reward Overoptimization, Causal Confusion).
   - VLM Language Conditioning & Contrastive Alignment (RT-2, Gated DeltaNet, Hyper-Connections, SupCon).

4. **Section 3: Anchored High-Frequency Visuomotor Control (`C*`) (~1.4 pages)**
   - 3.1 Dual-View DINOv3 Frontend & Dustbin-Augmented Patch Correspondence (exact equations for dustbin softmax, match confidence $p_{\text{match}}$, occlusion-gated 2D optical shift).
   - 3.2 Spatial-Anchored Memory Slots vs. Free Perceiver (exact 4x4+4x4 disjoint window partition + residual EEF bypass; curing slot collapse).
   - 3.3 Delay-Prefix-Conditioned Flow Matching DiT Action Expert (`concat` vs `adaln` vs `alt_ca`; LayerNorm + FP32-master stabilization).
   - 3.4 Sparse Language Conditioning with Supervised Contrastive Regularization (`L39 + SupCon` vs dense 10-layer `R2-H10`).

5. **Section 4: Action-Causal Latent World Model & Test-Time Planning Protocol (~1.1 pages)**
   - 4.1 Zero-GT Same-State 4-Way Physical Fork Collection (1,173 groups = 4,692 transitions; 950 train / 223 val).
   - 4.2 Counterfactual AdaLN-Zero Latent Dynamics $F_\phi$ (18.48M, dual-view DINOv3 `8x8` residual + 16D EEF residual + 4-way contrastive loss).
   - 4.3 Test-Time Best-of-N Evaluation (`Coverage@K`, offline progress scorer $V_\psi$, contrastive transition critic $Q_\psi$, batched `B=8` Flow inference).

6. **Section 5: Experimental Results (~2.8 pages)**
   - 5.1 Experimental Setup & Strict Zero-GT Protocol (LIBERO-Goal 10 tasks, rot180 + ImageNet norm, 10 Hz replanning, paired RNG, perturbation suite: `clean`, `pre_grasp_push`, `strong_push`, `post_grasp_slip`).
   - 5.2 Diagnosing Memory Slot Collapse (Table 1: 2x2 ablation + live representation probe: `PR`, `rel_rms`, `slot_mean` 91.4x jump, view balance).
   - 5.3 Architecture Sweep, Offline-vs-Closed-Loop Inversion, and Multi-Seed Verification (Table 2 + Figure 2: `A1, B1, C1, E1, E2, E3, C1+Dustbin, C*` + **3-seed mean ± std** of `C*` vs `E1` across Clean, Push, Slip!).
   - 5.4 Action-Causal Latent World Model & The Test-Time Planning Post-Mortem (Table 3: $F_\phi$ counterfactual audit; Table 4 + Figure 3: `Coverage@K` vs Phase 4a/4b paired MPC + Goodhart 5-second probe + Winner's Curse override analysis).
   - 5.5 VLM Language Conditioning & Paraphrase Drift (Table 5 + Figure 4: 10-layer Qwen4 cosine margin, `C10` vs `R2-H10` vs `C*+L39+SupCon` multi-seed).

7. **Section 6: Limitations & Conclusion (~0.6 pages)**
   - Honest scope boundaries (LIBERO-Goal 10-task benchmark, simulation-only, 18.5M task-domain WM vs generalist pretrained V-JEPA 2-AC, concrete path forward: anomaly-triggered sparse intervention + real-outcome RL critics).

8. **References + Appendix**
   - Appendix A: Per-Task Success Rate Breakdown (all 10 LIBERO-Goal tasks across models and seeds).
   - Appendix B: Detailed Hyperparameters, Perturbation Mechanics, and Audit Verification Ledger.
