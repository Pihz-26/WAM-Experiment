# ARIS Experiment Plan v2 (Completed & Revised After Cross-Model Review)

## 1. Unified Research Question & Frozen Claims
- **Core Question**: *Why do improved offline metrics and predictive world models fail to translate into improved closed-loop robotic manipulation?*
- **Primary Claims**:
  1. **Visual Memory Collapse & Offline--Online Decoupling**: Free Perceiver visual compression suffers severe memory slot collapse ($\mathrm{PR}=1.36$, 40.0% Clean SR). Disjoint $4\times 4 + 4\times 4$ spatially anchored memory with residual EEF fusion mitigates collapse ($91.4\times$ causal slot-ablation sensitivity) and doubles Clean SR to 80.0%. Across 8 architectures, offline `val_fm` inversely predicts closed-loop SR ($r=+0.82$).
  2. **Latent World-Model Test-Time Planning Post-Mortem**: Despite $+10\text{--}12$\,pp oracle `Cov@8` headroom and an 18.5M causal latent world model $F_\phi$ (81.7% vision-only / 93.8% joint 4-way ID on 223 held-out fork groups, 4.35 ms), 150 paired episodes (300 rollouts) per phase of 5 Hz Best-of-$N$ MPC drop $-20\text{--}42$\,pp, implicating Goodhart value hacking in $V_\psi$ (random $k_3$ wins 57.0% even on true MuJoCo futures) and uncalibrated frequent replacement in $Q_\psi$ (86.1%--87.1%, near the 87.5% unconditional uniform-random reference).
- **Exploratory / Secondary Outcomes (Honest Multi-Seed Resolution)**:
  - **Dustbin Correspondence (`C*` vs `E1`)**: 3-seed replication completed (`seed 0, 1, 2`). Peak single seed reaches 84/86% (`C*` seed 0), but 3-seed Clean/Push averages are tied (70.7% vs 70.3%, +0.3 pp) with $3.5\times$ wider sample SD (`E1` Slip has `n=2`). Downgraded from core claim to exploratory high-variance ablation that further illustrates seed-level offline--online decoupling.
  - **Auxiliary VLM Language Study (`R2-H10` vs `C*+L39+SupCon`)**: 2-seed replication completed (58.3 ± 2.4% sample SD vs 26.7% on 6 unseen paraphrases covering 3/10 tasks: Tasks 3, 4, 8), explicitly reported as a coupled multi-factor exploratory comparison.

## 2. Completed Experiment Blocks (Zero Simulator GT Leakage)

| Block | Benchmark / Protocol | Status |
|---|---|---|
| **B1: Memory Collapse & 2x2 Ablation** | LIBERO-Goal 10 tasks × 5 init (50 eps) + live representation probe | **COMPLETE** (`wam_results/pilot_2x2/`) |
| **B2: 8-Arch Sweep & 3-Seed Dustbin Check** | LIBERO-Goal Clean + Stage-1 Scheduled Push (`acc=4`, 3 ticks, tick 35–64) + Scheduled Slip (`acc=6`, 3 ticks, tick 90–139; 41/250 ended before tick 90) | **COMPLETE** (`pilot_arch/`, `pilot_dustbin/`, `multiseed/`) |
| **B3: Action-Causal Latent WM & 5 Hz MPC** | Strong perturbations (`acc=12` 5 ticks; `acc=14, -6z` 5 ticks); `Cov@K` (100 eps), 1,173 fork groups (223 val), Phase 4a & 4b (150 paired eps / 300 rollouts each) | **COMPLETE** (`wm_suite/`, `wm_phase4/`, `wm_phase4b/`) |
| **B4: Auxiliary VLM Language Check** | Frozen `Qwen4-35B-A3B` cosine inversion probe; `C10`, `R2-H10`, `C*+L39+SupCon` (2 seeds) on Clean, Push, and 6 unseen paraphrases (Tasks 3, 4, 8) | **COMPLETE** (`pilot_r2/`, `pilot_l39_para/`, `multiseed/`) |
