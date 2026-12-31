# Reproducing TinyStride

[Project overview](../README.md) · [Figure gallery](FIGURES.md) · [Data attribution](../data/README.md)

Choose a route based on what you want to check. Run commands from the repository root. The [technical report](../report/TinyStride_Technical_Report.pdf) covers the single split first and the later studies after it. The [five-fold supplement](../validation/README.md) gives the separate protocol for 540 grouped evaluations.

| Route | UCI archives | Training | What it checks |
|:--|:--:|:--:|:--|
| Offline explorer | No | No | Design selection under adjustable constraints |
| Release checks | No | No | Model integrity, classification metrics and ranking |
| Local demonstration | Yes | No | Example windows and fixed board inputs |
| Full replay | Yes | No | All 138 exports, held-out predictions and participant intervals |
| New training run | Yes | Yes | End-to-end experiment in an isolated directory |

## Open the explorer

Clone the repository and open [explorer.html](explorer.html) in a browser. The data and plotting code are embedded, and the page needs no connection. Under the default limits, nine of 36 designs qualify. The chosen design uses both sensors at 5 Hz with INT8 precision. Set the budget below 10,672 MACs to see the empty state. Reset restores the published limits.

## Set up Python

The reference environment used Linux x86-64 and Python 3.12. A CPU is sufficient. The full installation includes TensorFlow. Allow several GB of free space for packages, both archives and intermediate files.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
```

## Verify the release

```bash
python -m pytest -q tests/test_release.py tests/test_publication.py
```

One test skips until you generate local examples. The other checks verify SHA-256 digests, INT8 tensors, scores reconstructed from confusion counts, seed coverage, selection logic and the embedded data. The additional tests in `tests/test_pipeline.py` use synthetic signals to test implementation behavior.

## Run the demonstration

```bash
python data/download_data.py
python -m scripts.make_examples
python -m scripts.predict
python -m pytest -q
```

The example generator uses the first held-out window of each class for a fixed seed of 42. Stairs and sitting are misclassified in these five examples. These examples verify the input pipeline. The reported performance uses all 2,516 test windows for each seed.

For an independent recording, see [the acquisition guide](../firmware/README.md). Use the exact header `ax,ay,az,gx,gy,gz` for the released model. Acceleration includes gravity in m/s². Angular velocity is in rad/s. The CLI expects uniform sampling and uses non-overlapping five-second windows. For a 20 Hz file, run `python -m scripts.predict --hz 20 private_trials/Walking_1.csv`.

## Replay all 138 models

```bash
python data/download_data.py
python -m scripts.prepare
python -m scripts.prepare_har
python -m scripts.verify_models
```

Preparation creates local participant partitions, signal arrays and quality records. Replay uses the supplied models and independently recomputes validation and test scores, test confusion counts and WISDM bootstrap intervals. The paired interval for selected minus reference macro F1 should round to [−0.0148, +0.0306]. If the runtime differs, floating-point rounding or kernel implementations may alter predictions. Check the pinned environment before interpreting a mismatch.

The summary CSV stores the mean of three seed-level macro F1 values. For each seed, we pool window counts, compute F1 for each class and average across classes. For confidence intervals, we resample participants with replacement 2,000 times using identical draws across designs. This accounts for dependence among overlapping windows within a wearer. It does not capture variation across new train/test splits.

## Train from scratch

```bash
JOBS=2 bash scripts/reproduce.sh
```

The script creates a new directory under `runs/`, prints its location, copies source files and configuration, and reuses local raw data if both directories exist. Otherwise it downloads both datasets. Use `JOBS=1` for a lower memory footprint. Check `data/job*.log` in the new directory for progress. A failed run leaves its logs intact. Each new invocation starts a separate run.

The wrist grid has 36 trained networks, each converted to three precisions. The phone grid has 15 networks and two precisions. Nine classical baseline fits use statistical features. The final script also builds plots, the local demo and the explorer. The technical report describes the published run. Its prose requires review before use with new results.

## Redraw the figures and poster

Every figure uses one style file, [figures/style.py](../figures/style.py), and reads released tables. Figures 2 and 3 of the gallery also need the raw recordings.

```bash
python -m figures.gallery      # study 1, figures 1 to 10
python -m figures.overview     # README figure 1, light and dark
python -m validation.plot      # study 2
python -m extensions.plot      # studies 3 and 4
python -m figures.banner       # README banner and social preview
python -m scripts.report       # technical report, which numbers its figures in reading order
```

## Rebuild the web pages

```bash
python -m scripts.pages        # docs/index.html, explorer.html, validation.html and extensions.html
```

Each page combines a template in `docs/templates/` with one stylesheet (`base.css`), one chart library (`charts.js`) and the released tables. The numbers in the overview text are computed from those tables. The fonts in `docs/assets/fonts/` are Source Serif 4 and Source Sans 3 under the SIL Open Font License.

The study figures and the poster share the panels in `figures/panels.py` and the colors in `figures/style.py`. Navy, vermilion and cyan always name a sensor input. Type is Arial, or the bundled Liberation Sans where Arial is not installed. Both have the same letter widths.

The poster needs two extra packages. LibreOffice and Poppler create the PDF and preview.

```bash
python -m pip install python-pptx segno
python -m poster.build
soffice --headless --convert-to pdf --outdir poster poster/TinyStride_Yilin_Wang.pptx
pdftoppm -r 90 -singlefile -png poster/TinyStride_Yilin_Wang.pdf poster/TinyStride_Yilin_Wang
```

## Interpret the files

| File | Unit of observation |
|:--|:--|
| [summary.csv](../results/summary.csv) | One wrist design averaged over seeds, with selection flags and class F1 |
| [metrics.csv](../results/metrics.csv) | One wrist design and seed, with aggregate confusion counts |
| [contrasts.csv](../results/contrasts.csv) | One paired comparison with a participant interval |
| [uci_har.csv](../results/uci_har.csv) | One independently trained phone configuration and seed |
| [baselines.csv](../results/baselines.csv) | One classical algorithm and seed |
| [model_cost.csv](../results/model_cost.csv) | One wrist design with file, weight and activation sizes |
| [counts.csv](../results/counts.csv) | Participants and windows per split |
| [normalization.json](../models/normalization.json) | Training-only channel means and standard deviations per input |

Raw recordings, local examples and participant-level matrices stay outside the public release. The released CSVs contain aggregate counts. To rebuild figures that require training signals or participant matrices, run the relevant preparation or training steps. See [verification notes](../results/verification.txt) for the replay checks.
