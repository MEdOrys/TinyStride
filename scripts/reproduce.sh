#!/usr/bin/env bash
# Train study 1 in a fresh directory without changing the published measurements.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export MPLBACKEND=Agg
N=${JOBS:-1}
[[ "$N" =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p runs
dest=$(mktemp -d "$PWD/runs/experiment.XXXXXXXX")
echo "Run directory: $dest"
mkdir -p "$dest"/{results/figures,data,examples,firmware,docs/assets,report}
cp -R src configs scripts figures "$dest/"
cp -R docs/templates "$dest/docs/"
cp data/download_data.py "$dest/data/"
if [[ -d data/raw/wisdm && -d data/raw/uci_har ]]; then
  ln -s "$PWD/data/raw" "$dest/data/raw"
fi
cd "$dest"
export PYTHONPATH="$dest"
python data/download_data.py
python -m scripts.prepare
python -m scripts.prepare_har
python -m scripts.run_experiments baselines
pids=()
for ((i=0;i<N;i++)); do
  python -m scripts.workers "$i" "$N" >"data/job$i.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
python -m scripts.release
python -m figures.gallery
python -m scripts.predict
python -m scripts.model_cost
python -m scripts.explorer
python -m figures.overview
