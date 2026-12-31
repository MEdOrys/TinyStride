#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
n=${JOBS:-2}
[[ $n =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p runs/cv
worker() {
    local i=$1 start
    for ((start=i;start<180;start+=n*7)); do
        python -m validation.train "$start" "$((start+n*7))" "$n" || return 1
    done
}
pids=()
for ((i=0;i<n;i++)); do
    worker "$i" > "runs/cv/worker$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
