#!/usr/bin/env bash
# Needs the finished five-fold study in runs/cv and WISDM in data/raw. Safe to rerun: finished work is kept.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
mkdir -p runs/ext
both() { local a b s=0; "$@" 0 & a=$!; "$@" 1 & b=$!; wait $a || s=1; wait $b || s=1; return $s; }
stress() { python -m extensions.perturb "$1" 2 >> "runs/ext/stress$1.log" 2>&1; }
window() { local i; for ((i=$1; i<120; i+=14)); do python -m extensions.windows "$i" "$((i+14))" 2 >> "runs/ext/window$1.log" 2>&1 || return 1; done; }
both stress
[[ -f runs/ext/win10.npz ]] || python -m extensions.windows prepare
both window
python -m extensions.summary
python -m extensions.plot
python -m extensions.web
