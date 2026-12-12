#!/usr/bin/env bash
# Separate simulation (Python 3.10) and analysis (Python 3.12) environments.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mode=${1:-paper}
ana=${ANALYSIS_PYTHON:-python}
sim=${SIM_PYTHON:-python}
case "$mode" in
  simulate|all)
    : "${LIBERO_ROOT:?Set LIBERO_ROOT to an absolute LIBERO checkout}"
    : "${DREAMWAM_ROOT:?Set DREAMWAM_ROOT to an absolute DreamWAM checkout}"
    "$sim" simulate.py cabinet 0 1
    "$sim" simulate.py rack 1 2
    "$sim" encode.py
    "$sim" probe.py export 1 2
    "$sim" infer.py
    "$sim" probe.py execute 1 2
    "$sim" onpolicy.py
    "$sim" brake.py
    "$sim" timing.py
    ;;
  paper|analysis|verify) ;;
  *) echo "usage: $0 {paper|analysis|verify|simulate|all}" >&2; exit 2 ;;
esac
if [[ "$mode" == all || "$mode" == analysis ]]; then
    "$ana" evaluate.py
    "$ana" probe_stats.py
    "$ana" closed.py
    "$ana" timing_stats.py
    "$ana" figures.py
    "$ana" tables.py
fi
if [[ "$mode" == verify || "$mode" == analysis || "$mode" == all ]]; then
    "$ana" verify.py
fi
if [[ "$mode" != simulate && "$mode" != verify ]]; then
    ./build.sh
fi
