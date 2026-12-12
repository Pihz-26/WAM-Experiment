# Research output manifest

ARIS Codex skills at ae2e4ae49d12ed8cce01f4927c43c7ade97271df, used in this project on 2026-12-12. Local execution included human-directed topic selection, an experiment roadmap, pilot amendments, script execution, manuscript drafting, cross-review and a fresh evidence audit. No external submission has been made.

| Stage | Artifacts | Scope |
|---|---|---|
| experiment-plan | refine-logs/EXPERIMENT_PLAN.md, research/plan.sha256 | Original design and pilot change |
| experiment tracking | refine-logs/EXPERIMENT_TRACKER.md, research/PROBE.md | Later exploratory comparisons and their chronology |
| simulation | simulate.py, runs/, results/episodes.csv | Cabinet outcomes and rack lift prefixes |
| visual features | encode.py, features/ | Local DINOv2 cache |
| monitor fitting | evaluate.py, results/monitors.csv, results/decisions.csv.gz | Per-decision and aggregate results |
| action tests | probe.py, infer.py, inputs/, actions/, executed/ | Scripted handoff and crossed inputs |
| paired analysis | probe_stats.py, results/chunks.csv, results/effects.csv | Physical and command measurements |
| policy | onpolicy.py, onpolicy/, results/onpolicy.csv | From-reset traces |
| sensor-initiated override | brake.py, brakes/, closed.py, results/closed.csv | Alarm timing and paired trajectories |
| prescribed override | timing.py, timing/, timing_stats.py, results/timing.csv | Five delays from the known fork |
| paper-write | research/PAPER_PLAN.md, research/NARRATIVE_REPORT.md, paper/*.tex, paper/main.bib | CVPR manuscript and generator inputs |
| figures and tables | figures.py, tables.py, closed.py, timing_stats.py, paper/*.pdf | Evidence visualizations and tables |
| cross-review | research/route.json, research/REVIEW_CHANGES.md | Independent context, same model family |
| paper-claim-audit | research/audit-route.json, research/independent-audit.md, paper/PAPER_CLAIM_AUDIT.* | Numeric review and disposition |
| build | build.sh, run.sh, verify.py, output/pdf/After_the_Bottle_Slips.pdf | Checked local paper |
| provenance | research/weights.sha256, vendor/, requirements*.txt | Weight digests, dependency patch and runtime versions |

The exact [CVPR 2026 author kit](https://github.com/cvpr-org/author-kit/tree/CVPR2026-v1%28latex%29) supplies cvpr.sty and ieeenat_fullname.bst. The anonymous PDF intentionally contains no prospective public repository address. The local Git project excludes temporary files, dependencies, workstation setup, and the large generated feature/visual caches. The data used for numeric verification stay with the source.
