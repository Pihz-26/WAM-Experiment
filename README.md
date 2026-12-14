# Anchored Flow Control and the Test-Time Planning Bottleneck in World-Action Manipulation

**CVPR 2026 Submission Manuscript (Built via ARIS)**

[English Paper PDF (CVPR 2026, 10 pp.)](output/pdf/Anchored_Flow_Control_WAM.pdf) · [LaTeX Source](paper_v2/main.tex) · [Quantitative Claim Audit (8/8 PASS)](research/WAM_CLAIM_AUDIT.md) · [ARIS Experiment Plan](refine-logs/EXPERIMENT_PLAN_V2.md) · [ARIS Paper Plan](research/PAPER_PLAN_V2.md) · [Core WAM Code](wam_code/) · [Verified JSON Results](wam_results/verified_summary.json)

### Quick Verification & Rebuild (Paper v2)
```bash
python3 wam_analyze.py          # Aggregate all raw per-episode JSONs -> wam_results/verified_summary.json
python3 wam_audit.py            # Run independent 8-check quantitative claim audit -> research/WAM_CLAIM_AUDIT.md
# Rebuild vector figures, LaTeX tables, and CVPR 2026 PDF:
python3 wam_arch_fig.py && python3 wam_figures.py && python3 wam_tables.py
(cd paper_v2 && latexmk -pdf -interaction=nonstopmode main.tex)
```

---

## Archive: Earlier Single-Task DreamWAM Probe (`After the Bottle Slips`)

# After the Bottle Slips

**Separating Action Sensitivity from Physical Recovery in a World Action Model**

[English paper](output/pdf/After_the_Bottle_Slips.pdf) · [LaTeX](paper/main.tex) · [Paired rollouts](results/closed.csv) · [Monitor results](results/monitors.csv) · [Study design](research/PROBE.md)

This repository studies a released DreamWAM-Joint checkpoint in LIBERO Goal. It separates three questions. Does a post-slip observation change predicted actions? Does the object actually rise? If a known retry is available, when should it be invoked?

## What was measured

| Protocol | Evidence | Interpretation |
|---|---|---|
| Scripted handoff to DreamWAM | 25 matched reset pairs, 100 predicted chunks, 50 physically consistent executions | Zero of 25 slipped bottles rose above 5 cm within 32 actions. Mixed inputs were never executed. |
| DreamWAM from reset | 25 pairs, replanning every 10 steps, 200-action cutoff | 24 nominal and 8 perturbed successes. Of 20 perturbed runs with a low bottle at the end of the intervention, 7 eventually reached the goal. |
| Retry selection | 25 cabinet test IDs, three conditions, both continuations | Scripted retry uses known waypoints. All 75 retries succeeded. Cost and false alarms matter. |
| Detection transfer | 25 rack test IDs at half lift command | Only lift detection was evaluated. No claim of successful rack placement. |
| Timing | Immediate or deferred aperture alarm and five privileged times | The outcome is horizontal displacement after 24 ticks. Opening can itself cause a drop. |

All statistics concern this simulation and a single sampling seed. The intervention lowers sliding friction on all geometries. The official benchmark protocol and the custom experiments differ. The policy weights are frozen. No VLA or WAM backbone was trained here.

## Read or rebuild

The existing PDF includes all aggregate monitor settings and an individual rollout ledger. With TeX Live, latexmk, pdflatex and bibtex, run the following from the project root. The official CVPR 2026 style and bibliography files are included.

```bash
./run.sh paper
```

On the original workstation, `./local.sh verify` checks the measurements and `./local.sh analysis` rebuilds summaries, tables, figures and the paper from cached experiments. The workstation wrapper and absolute paths stay outside Git. For a portable verification of the recorded outcomes, use a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
./run.sh verify
```

Verification covers the saved paired policy trajectories, timed interventions, 100 action arrays, 50 executions, and 21,000 individual monitor decisions. If local scripted runs are present, it also verifies 147 paired histories before their retry decision. It does not independently validate manually written prose. The paper and reference results describe a fixed run. A fresh run that differs from those counts should be examined before using its output in a manuscript.

## Reproduce from simulation

Use a **fresh checkout or separate copy** for new experiments. Existing arrays are reused to support resuming. To regenerate the simulation from scratch, move the generated directories `runs features inputs actions executed onpolicy brakes timing` outside that copy before starting. Keep the reference project intact. Set the following absolute paths to your local installations.

```bash
export DREAMWAM_ROOT=/path/to/DreamWAM
export LIBERO_ROOT=/path/to/LIBERO
export SIM_PYTHON=/path/to/simulation-environment/bin/python
export ANALYSIS_PYTHON=/path/to/analysis-environment/bin/python
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
./run.sh simulate
./run.sh analysis
```

1. Use [DreamWAM](https://github.com/hustvl/DreamWAM/tree/7c35d7d094b86fc65721cd26dfbc3194addb8fd0) at `7c35d7d` and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) at `8f1084e`. LIBERO_ROOT contains libero/libero/assets and the Goal BDDL and initialization files. The script generates an isolated configuration under tmp.
2. In a clean copy of that DreamWAM revision, apply the supplied patch once with `git -C "$DREAMWAM_ROOT" apply "$PWD/vendor/dreamwam-local.patch"`. It preserves local CPU text encoding, prompt caching and an optional export path. Video export is off. The patch is distributed with the upstream Apache 2.0 license. It is already applied on the original workstation.
3. Use a Python 3.10 simulation environment with the upstream DreamWAM requirements, then install `requirements-sim.txt`. Our PyTorch build used CUDA 12.8. Use a working NVIDIA EGL driver. Fetch the joint checkpoint, VAE, UMT5 and tokenizer following the upstream instructions. Keep the upstream directory structure. The exact asset digests are in [weights.sha256](research/weights.sha256). DINOv2-S/14 is pinned in encode.py and may download on first use. No weights or original benchmark assets are redistributed.
4. Use a separate Python 3.12 environment for requirements.txt. Scripts were tested with an RTX 3090. The default launcher is serial. The local run sharded initial states across independent processes. Each episode reseeds and resets the environment. Hardware, rendering and library differences can change a rollout.

## Data and code map

- `simulate.py` generates recorded prefix pairs and terminal outcomes. A local pre-existing Cartesian waypoint routine informed this controller. `encode.py` extracts frozen visual features. `evaluate.py` fits prototypes and logistic probes.
- `probe.py` exports observations, then reconstructs histories to execute the matched outputs of `infer.py`. `probe_stats.py` scores the four modality combinations with reset-level resampling.
- `onpolicy.py` records actual receding-horizon rollouts. `brake.py` replays to a sensor alarm. `timing.py` changes the switch time using privileged knowledge. `closed.py` and `timing_stats.py` analyze these traces.
- `figures.py` and `tables.py` generate paper assets alongside the plots written by the analysis modules. `verify.py` cross-checks the arrays and summaries.
- `results/` contains all tables and compressed decision-level data. Units in closed.csv are metres for after24 and finger gaps, centimetres for normal/fast/boundary, and ticks for fork and alarm. Alarm 10000 means no trigger. Timing columns d0 through d16 are horizontal centimetres and the suffix z denotes vertical centimetres. In the code, slick denotes the reduced-friction intervention.
- `runs/`, `features/` and `inputs/` are local generation caches excluded from Git. The full analysis requires those caches or a simulation rerun. The smaller decision logs, action arrays, and policy trajectories support verification without redistributing checkpoints.

## Research process

The project used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/ae2e4ae49d12ed8cce01f4927c43c7ade97271df) through its Codex skills. See [experiment plan](refine-logs/EXPERIMENT_PLAN.md), [protocol amendments](research/PROBE.md), [paper plan](research/PAPER_PLAN.md), and [manifest](MANIFEST.md). The first six planning pairs were kept in the full set and are identified separately. Timing analyses were exploratory. This is a course project with anonymous authorship in the PDF.

### Data conventions and caveats

The scripted NPZ field `commands` is the intended action before the actuator override. In a delayed grasp the commanded gripper value is +1 while the simulator receives -1 through lift tick 16. The vertical command used to align features is unchanged. The on-policy files hold actual predicted chunks, of which at most ten actions are used per planning call. A fork is the first recorded height crossing, not a contact sensor. A low bottle at fork+24 is a height proxy. Four perturbed bottles ended around 2.27 cm above their initial height and failed the task without meeting the 1 cm definition.

The 2 mm tolerance and single-fault probes were added after reviewing initial test outcomes. Their scores are exploratory. The complementary 10 mm alarm uses running hand height, current aperture and the close command. Its initial six pairs informed rule design. The earlier override can alter the object position independently of whether it helps placement.
