# ARIS Strict Quantitative Claim Audit (Paper v2 — Post-Review)

**Verdict: PASS** (9/9 checks passed)

| Check | Verdict | Verified Evidence |
|---|---|---|
| 2x2 Clean SRs (40/80/50/64%) | **PASS** | C0=0.40, C1=0.80, C2=0.50, C3=0.64 |
| Seed-0 Arch Sweep & Offline-Online Inversion (r=+0.82) | **PASS** | C*=84/86%, E2=68% (val_fm=0.2576), r=+0.8169 |
| Multi-seed Clean/Push/Slip/Avg Sample SD (ddof=1) & Exact n=2/n=3 | **PASS** | C* avg=70.7 $\pm$ 15.6\%, E1 avg=70.3 $\pm$ 4.5\%, E1 slip=70.0 $\pm$ 0.0\% ($n=2$) |
| Scheduled-Slip Early Termination Disclosed (41/250 = 16.4%) | **PASS** | 41/250 (16.4%) ended before tick 90 |
| Coverage@8 Headroom (+12pp push, +10pp slip) | **PASS** | push=0.80->0.92, slip=0.74->0.84 |
| Phase 4a (V_psi) 150 paired episodes / 300 rollouts | **PASS** | resc=4, regr=63, clean=0.80->0.38 |
| Phase 4b (Q_psi) 150 paired episodes / 300 rollouts & 87.5% random baseline noted | **PASS** | resc=10, regr=49, clean=0.76->0.56, ov=86.1% |
| Auxiliary Language Clean/Push/Para (C10=78/76%, R2-H10=78/78/26.7%, L39=58.3±2.4%, 3/10 tasks) | **PASS** | C10 push=76.0%, R2-H10=8/30 (26.7%), L39=58.3 $\pm$ 2.4\%, paraphrase tasks=[3, 4, 8] |
| BibTeX Integrity (Fast-WAM authors, Qwen4, ARIS software citation) | **PASS** | Verified Fast-WAM authors, Qwen4-35B-A3B model card, and ARIS commit citation |
