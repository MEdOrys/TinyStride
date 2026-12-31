<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner-light.svg" alt="TinyStride. How little data does a wrist classifier need? 51 participants, 36 designs, 5 held-out folds, 4 sampling rates." width="100%">
  </picture>
</p>

<h3 align="center">Sampling rate and quantization for wrist activity recognition</h3>

<p align="center">
  <a href="https://medorys.github.io/TinyStride/"><b>Project site</b></a> &nbsp;·&nbsp;
  <a href="https://medorys.github.io/TinyStride/explorer.html"><b>Design explorer</b></a> &nbsp;·&nbsp;
  <a href="https://medorys.github.io/TinyStride/validation.html"><b>Five-fold results</b></a> &nbsp;·&nbsp;
  <a href="https://medorys.github.io/TinyStride/extensions.html"><b>Sensors and robustness</b></a>
  <br>
  <a href="poster/TinyStride_Yilin_Wang.pdf">Research poster</a> &nbsp;·&nbsp;
  <a href="report/TinyStride_Technical_Report.pdf">Technical report</a> &nbsp;·&nbsp;
  <a href="results/summary.csv">Results</a> &nbsp;·&nbsp;
  <a href="docs/FIGURES.md">Figures</a> &nbsp;·&nbsp;
  <a href="docs/REPRODUCE.md">Reproduction guide</a>
</p>

---

**Wearable classifiers often sample motion faster than they need to.** TinyStride measures how far the sampling rate, the sensors and the numerical precision can be reduced before recognition suffers. We trained small 1D convolutional networks on wrist recordings of 51 people doing five activities. Every test score comes from people the model never saw.

<p align="center">
  <a href="https://medorys.github.io/TinyStride/"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/site-dark.png">
  <img src="docs/assets/site-light.png" alt="Project site. Choose a sampling rate and sensors to see how many readings, how much computation and how much accuracy remain." width="100%">
  </picture></a>
  <br><sub>Choose a sampling rate and sensors on the <a href="https://medorys.github.io/TinyStride/">project site</a> to see what the network reads, what it costs and how well it scores.</sub></p>

## Key findings

| | Question | Answer |
|:-:|:--|:--|
| [**1**](#1--sampling-rate-and-precision) | How far can the sampling rate fall? | With both sensors, a 5 Hz INT8 model scored **81.71%** macro F1 and the 20 Hz FP32 reference 81.55%, with **75.3% fewer** multiply–accumulates (MACs). |
| [**2**](#2--generalization-to-new-wearers) | Do scores depend on who is tested? | Strongly. Validation minus test ranged from **−15.79 to +7.89** points across five folds. |
| [**3**](#3--the-value-of-a-gyroscope) | Is a gyroscope necessary? | We found no benefit at 5 Hz, where the accelerometer alone scored 82.48%. At 10 Hz it added **2.17** points, mainly on stairs. |
| [**4**](#4--robustness-to-wear-and-sensor-faults) | What disturbs the models? | Watch angle. A 30° rotation cost **5.2 to 8.7** points. INT8 was nearly as stable as FP32. |

<sub>Macro F1 is pooled over five participant-disjoint folds and averaged over three training seeds. Differences are in percentage points. Intervals and limits appear in each study. Device energy was not measured.</sub>

## Design

![Study design from wrist signals to held-out people](results/figures/fig1_framework.png)

**36 designs** cross three sensor inputs, four sampling rates and three numerical formats. All use the same network, five-second windows and training settings. A design qualifies if it fits within 32 KiB and 100,000 MACs per window and its validation F1 is within 0.02 of the reference. Among those we pick the fewest MACs. Test scores play no role in selection.

| Study | Test people | Networks | Evaluations | Protocol |
|:--|--:|--:|--:|:--|
| 1 · Single split, with phone replication | 8 wrist, 9 phone | 51 | 138 | [docs/STUDY1.md](docs/STUDY1.md) |
| 2 · Five-fold validation | 51 | 180 | 540 | [validation/](validation/README.md) |
| 3 · Gyroscope | 51 | from study 2 | from study 2 | [extensions/](extensions/README.md#is-a-gyroscope-necessary) |
| 4 · Robustness and window length | 51 | 120 | 3,720 | [extensions/](extensions/README.md#how-robust-are-the-models) |

## Results

### 1 · Sampling rate and precision

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/overview-dark.png">
  <img src="docs/assets/overview.png" alt="Test macro F1 at four sampling rates for three sensor inputs, with MAC counts and file sizes for the reference and selected designs">
</picture>

**Figure 1 | Lower sampling cuts computation and integer weights cut file size.** **a**, Test macro F1 of FP32 models in the original split, averaged over three seeds. Shaded bars show 95% intervals over eight test participants. **b**, Cost of the selected 5 Hz INT8 design (blue) within that of the 20 Hz FP32 reference (grey).

In the original split the selected design scored 0.808 on eight unseen people and the reference 0.802. The paired 95% interval of the difference was −0.0148 to +0.0306, so the data establish neither superiority nor equivalence. Performance fell at 2 Hz on the wrist and in a separate phone dataset. [Read study 1 →](docs/STUDY1.md) · [Design explorer](https://medorys.github.io/TinyStride/explorer.html)

### 2 · Generalization to new wearers

![Validation and test scores by fold, participant scores, sampling-rate curves and activity scores](docs/assets/validation.png)

**Figure 2 | The validation–test gap changes sign across groups of people.** **a**, Validation and test macro F1 by fold for the 5 Hz INT8 design. Numbers give validation minus test in percentage points. The original split is shown separately. **b**, Scores of the 51 held-out participants, one dot each, in bins of five points. **c**, Pooled macro F1 of INT8 models. **d**, Pooled F1 by activity. Shaded bars in **c** show 95% participant bootstrap intervals.

| Both sensors | Pooled macro F1 (95% CI) | Test F1, mean ± SD of folds | Mean gap | Participant median (IQR) |
|:--|--:|--:|--:|--:|
| 20 Hz FP32 | 81.55% (77.90–84.99) | 81.49 ± 3.28% | −0.34 | 84.17% (74.87–90.53) |
| 5 Hz INT8 | 81.71% (77.60–85.32) | 81.70 ± 4.21% | −2.06 | 86.31% (71.17–91.81) |

The paired difference was +0.16 points (95% CI −1.04 to +1.20). The 11.96-point gap of the original split was not a general pattern and mostly reflected who was in each group. Three folds selected the accelerometer at 5 Hz, one selected both sensors at 10 Hz and one had no eligible design. The dual-sensor 5 Hz design of the original split was not selected in any fold. [Read study 2 →](validation/README.md) · [Interactive results](https://medorys.github.io/TinyStride/validation.html)

### 3 · The value of a gyroscope

![Gain from the gyroscope by sampling rate, by activity, and accuracy against computation](docs/assets/gyroscope.png)

**Figure 3 | A gyroscope helped at 10 Hz and not at 5 Hz.** INT8 models. **a**, Macro F1 with both sensors minus accelerometer only. **b**, The same gain by activity. **c**, Macro F1 against computation, on a logarithmic axis. Shaded bars show 95% participant bootstrap intervals. Points in **a** and **b** are filled where the interval excludes zero.

The accelerometer alone at 5 Hz scored 82.48%. The best INT8 design, both sensors at 10 Hz, scored 83.12% with 2.5 times the MACs. The difference was +0.64 points (95% CI −0.88 to +2.22). [Read study 3 →](extensions/README.md#is-a-gyroscope-necessary) · [Interactive results](https://medorys.github.io/TinyStride/extensions.html)

### 4 · Robustness to wear and sensor faults

![Macro F1 under rotation, noise and other window lengths, with a table of losses for all five disturbances](docs/assets/robustness.png)

**Figure 4 | Rotation hurt every design, and 5 Hz models tolerated noise better.** INT8 models. **a**, **b**, Macro F1 under simulated rotation and noise, without retraining. **c**, Networks retrained at 5 Hz for each window length. Shaded bars show 95% participant bootstrap intervals. **d**, Change from the undisturbed score at every level, in percentage points. Bold values have a 95% interval that excludes zero.

The low-pass filter of the 5 Hz pipeline probably explains much of its tolerance to noise. Losing 20% of samples at random cost at most 0.51 points. [Read study 4 →](extensions/README.md#how-robust-are-the-models) · [Interactive results](https://medorys.github.io/TinyStride/extensions.html)

## Limits

- **One cohort.** All wrist results come from the 51 WISDM participants and five activities.
- **Simulated conditions.** Lower rates and disturbances were computed from 20 Hz recordings. New devices remain untested.
- **Uncertainty.** Intervals hold the trained models and folds fixed and are not adjusted for multiple comparisons. No equivalence margin was set.
- **Hardware.** MACs count convolution and dense layers. Latency, battery life and energy on a device remain unmeasured.

## Research poster

<a href="poster/TinyStride_Yilin_Wang.pdf"><img src="poster/TinyStride_Yilin_Wang.png" alt="A1 research poster presented by Yilin Wang covering all four studies" width="100%"></a>

**Presenter · Yilin Wang** &nbsp;·&nbsp; [A1 PDF](poster/TinyStride_Yilin_Wang.pdf) &nbsp;·&nbsp; [Editable PowerPoint](poster/TinyStride_Yilin_Wang.pptx) &nbsp;·&nbsp; [Source](poster/build.py)

## Get started

```bash
git clone https://github.com/MEdOrys/TinyStride.git && cd TinyStride
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

| Goal | Starting point |
|:--|:--|
| Adjust the budget and compare all designs | [Design explorer](https://medorys.github.io/TinyStride/explorer.html), or open [docs/explorer.html](docs/explorer.html) from a clone to work offline |
| Run the selected model | [Seed 42 model](models/int8/FUSION_5_s42.tflite) · [Input contract](examples/demo.json) · [Inference guide](docs/REPRODUCE.md#run-the-demonstration) |
| Verify the published numbers | [Validation and test replay](docs/REPRODUCE.md#replay-all-138-models) · [Checksums](results/sha256.json) |
| Repeat a study | [Study 1](docs/REPRODUCE.md#train-from-scratch) · [Study 2](validation/README.md#reproduction) · [Studies 3 and 4](extensions/README.md#reproduction) |
| Redraw the figures and poster | [Figure guide](docs/REPRODUCE.md#redraw-the-figures-and-poster) · [Gallery](docs/FIGURES.md) |
| Plan a device experiment | [Board replay and personal recording protocol](firmware/README.md) |

<details>
<summary><b>Repository structure</b></summary>

```text
TinyStride
├── src/           signal processing, network, quantization, metrics, selection rule
├── scripts/       study 1 pipeline, model replay, inference, web pages, report
├── validation/    study 2: protocol, training, statistics
├── extensions/    studies 3 and 4: protocol, disturbances, statistics
├── figures/       shared figure style and panels, study 1 figures, banner
├── poster/        A1 poster and its source
├── report/        technical report
├── docs/          interactive pages, guides, images
├── configs/       one file with every experimental setting
├── data/          download script and attribution
├── models/        108 wrist and 30 phone exports of study 1
├── results/       aggregate tables of every study
├── notebooks/     short analyses of the study 1 tables
├── examples/      input contract of the demonstration model
├── firmware/      board replay sketch and recording protocol
└── tests/         checks of the pipeline and the published numbers
```

</details>

## Data and citation

This project builds on the original TinyStride study design and source archive. Cite the software using [CITATION.cff](CITATION.cff) and credit both datasets.

1. Weiss, G. (2019). [WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://doi.org/10.24432/C5HK59). UCI Machine Learning Repository.
2. Reyes-Ortiz, J. et al. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository.

[Data processing and attribution](data/README.md) · [License](LICENSE)
