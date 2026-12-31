#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d runs/cv && ${RESUME:-0} != 1 ]]; then
    echo 'Move runs/cv aside for a new run. Set RESUME=1 only for identical inputs and code.' >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash validation/fit.sh
python -m validation.evaluate
python -m validation.summary
python -m validation.gap
python -m validation.web
python -m validation.plot
