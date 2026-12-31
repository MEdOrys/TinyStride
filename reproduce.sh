#!/usr/bin/env bash
# Train in a fresh directory without changing the published measurements.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export MPLBACKEND=Agg
N=${JOBS:-1}
[[ "$N" =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p runs
dest=$(mktemp -d "$PWD/runs/experiment.XXXXXXXX")
echo "Run directory: $dest"
mkdir -p "$dest"/{results/figures,data,examples,firmware,docs,report}
cp -R src configs "$dest/"
cp ./*.py "$dest/"
cp docs/{explorer.html.in,overview.py} "$dest/docs/"
cp data/download_data.py "$dest/data/"
if [[ -d data/raw/wisdm && -d data/raw/uci_har ]]; then
  ln -s "$PWD/data/raw" "$dest/data/raw"
fi
cd "$dest"
python data/download_data.py
python prepare.py
python prepare_har.py
python run_experiments.py baselines
pids=()
for ((i=0;i<N;i++)); do
  python workers.py "$i" "$N" >"data/job$i.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python release.py
python illustrate.py
python predict.py
python model_cost.py
python dashboard.py
python docs/overview.py
