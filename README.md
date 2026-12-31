<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
    <img src="docs/banner-light.svg" alt="TinyStride. How little data does a wrist classifier need? 51 participants, 36 designs, 5 held-out folds, 4 sampling rates." width="100%">
  </picture>
</p>

<h3 align="center">Sampling rate and quantization for wrist activity recognition</h3>

<p align="center">
  <a href="https://medorys.github.io/TinyStride/"><b>Interactive demo</b></a> &nbsp;·&nbsp;
  <a href="https://medorys.github.io/TinyStride/validation.html"><b>Five-fold results</b></a> &nbsp;·&nbsp;
  <a href="https://medorys.github.io/TinyStride/extensions.html"><b>Gyroscope and robustness</b></a>
  <br>
  <a href="poster/TinyStride_Yilin_Wang.pdf">Research poster</a> &nbsp;·&nbsp;
  <a href="report/TinyStride_Technical_Report.pdf">Technical report</a> &nbsp;·&nbsp;
  <a href="results/summary.csv">Results</a> &nbsp;·&nbsp;
  <a href="docs/FIGURES.md">Figures</a> &nbsp;·&nbsp;
  <a href="docs/REPRODUCE.md">Reproduction guide</a>
</p>

---

TinyStride measures how far the sampling rate, the sensors and the numerical precision of a wrist activity classifier can be reduced before recognition suffers. It trains small 1D convolutional networks on five WISDM activities and tests them on people the models never saw.

## Key findings

| Question | Answer | Evidence |
|:--|:--|:--|
| **Can a wrist model run at a quarter of the sampling rate?** | A 5 Hz INT8 model scored 81.71% macro F1 and the 20 Hz FP32 reference 81.55%, with 75.3% fewer multiply–accumulates. | [Study 2](#study-2--five-fold-participant-validation) |
| **Do scores depend on who is tested?** | Strongly. Across folds, validation minus test ranged from −15.79 to +7.89 points for the same design. | [Study 2](#study-2--five-fold-participant-validation) |
| **Is a gyroscope necessary?** | Not at 5 Hz, where we found no benefit. At 10 Hz it added 2.17 points, mainly on stairs. | [Study 3](#study-3--is-a-gyroscope-necessary) |
| **What disturbs the models?** | Watch orientation. A 30° rotation cost 5.2 to 8.7 points. INT8 was nearly as stable as FP32. | [Study 4](#study-4--what-disturbs-the-models) |

<sub>Scores are pooled over five participant-disjoint folds and averaged over three training seeds. Intervals and limits appear in each study. Device energy was not measured.</sub>

## Study 1 · Original single-split study

**[Launch the interactive demo ↗](https://medorys.github.io/TinyStride/)** · Adjust the compute budget, compare 36 designs and export your results directly in the browser.

**How much computation can a wrist classifier save while preserving recognition performance?** On five WISDM activities, a 5 Hz model using both sensors and INT8 weights required **75.3% fewer multiply–accumulates** per window than the 20 Hz FP32 reference. Its test macro F1 was **0.808**, compared with **0.802** for the reference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview-dark.png">
  <img src="docs/overview.png" alt="Sampling frequency versus macro F1 for three sensor inputs, alongside MAC counts and model file sizes for the reference and selected designs">
</picture>

**Figure 1.** **a**, Test macro F1 at four simulated sampling rates, averaged over three seeds with FP32 weights. **b**, The selected model processes 25 time steps per window instead of 100. Fewer time steps reduce computation. Integer quantization reduces file size. [Figure source](docs/overview.py)

### Experimental design

We studied walking, jogging, stair use, sitting and standing. We aligned wrist acceleration and angular velocity, split recordings at gaps longer than 250 ms and filtered signals before downsampling. Every design used the same 17,329 five-second windows with 50% overlap.

| Cohort | Training | Validation | Test | Purpose |
|:--|--:|--:|--:|:--|
| WISDM · wrist | 35 people | 8 | 8 | Select the design and evaluate it on unseen wearers |
| UCI HAR · phone | 17 people | 4 | 9 | Retrain on six activities and check the sampling trend |

A fixed 1D convolutional network used three sensor inputs (accelerometer, gyroscope or both), four rates (2, 5, 10 or 20 Hz) and three export formats (FP32, FP16 or INT8). Each of the **36 designs** was evaluated with three training seeds, giving 108 wrist evaluations. Phone replication added 30 evaluations.

### What qualified for selection?

Nine designs met all three limits. A model had to fit within **32 KiB** and **100,000 MACs** per window, with validation macro F1 at most **0.02** below the reference. We minimized MACs, then file size, then preferred the higher validation score. Test scores played no role in selection.

| Measure | Reference · 20 Hz FP32 | Selected · 5 Hz INT8 |
|:--|--:|--:|
| Input samples × channels | 100 × 6 | 25 × 6 |
| MACs per window | 125,392 | **31,024** |
| LiteRT file size | 15,064 bytes | **9,280 bytes** |
| Validation macro F1 | 0.9448 | 0.9277 |
| Test macro F1, mean ± seed SD | 0.8023 ± 0.0157 | 0.8081 ± 0.0283 |
| Test accuracy | 80.26% | 80.82% |

**Uncertainty.** The mean test F1 difference was +0.0058. The paired 95% interval from 2,000 participant bootstrap samples was −0.0148 to +0.0306. With eight test wearers and one split, these data establish neither superiority nor equivalence.

**Why use both sensors?** At 5 Hz, the accelerometer-only INT8 model scored 0.9203 on validation, below the 0.92485 floor. The dual-sensor design cleared that floor at 0.9277. This decision depends on the chosen tolerance.

### Where does the model fail?

![Row-normalized activity confusion matrices for the reference and selected classifiers](results/figures/fig8_confusion.png)

**Figure 2.** Across the three seeds, the selected classifier labelled 40.0% of sitting windows as standing and 24.5% of stair windows as walking. Jogging had the highest class F1 (0.955). [Confusion counts](results/metrics.csv)

**Independent replication.** On UCI HAR, the retrained INT8 model scored 0.891 at 5 Hz and 0.836 at 2 Hz. The decline at 2 Hz appeared in both datasets. Device placement, labels and window duration differ, so this experiment does not demonstrate direct transfer from wrist to phone. [Phone results](results/uci_har.csv)

**Hardware limits.** MACs count convolution and dense layers only. The study used offline filtering. The saved model is 38.4% smaller, but device latency, battery life and energy consumption remain unmeasured.

## Study 2 · Five-fold participant validation

**How does the result hold up for new wearers?** We repeated the wrist study with five-fold cross-validation grouped by participant, so each of the 51 participants was tested once. This gave 180 trained networks and 540 test evaluations. It is separate from the original single split above.

**[Explore the five-fold results ↗](https://medorys.github.io/TinyStride/validation.html)** · [Methods and full results](validation/README.md) · [Data tables](results/validation/)

| Both sensors | Pooled macro F1 (95% CI) | Test F1, mean ± SD of folds | Mean gap (pp) | Participant median (IQR) |
|:--|--:|--:|--:|--:|
| 20 Hz FP32 | 81.55% (77.90–84.99) | 81.49 ± 3.28% | −0.34 | 84.17% (74.87–90.53) |
| 5 Hz INT8 | 81.71% (77.60–85.32) | 81.70 ± 4.21% | −2.06 | 86.31% (71.17–91.81) |

![Validation and test scores by fold, participant scores, sampling-rate curves and activity scores](docs/validation.png)

**Cross-validation figure.** **a**, Validation and test macro F1 by fold for the 5 Hz INT8 design, with the original split shown separately. **b**, Scores of the 51 held-out participants. **c**, Pooled macro F1 of INT8 exports with 95% participant bootstrap intervals. **d**, Pooled F1 by activity. [Figure source](validation/plot.py)

- **5 Hz INT8 and 20 Hz FP32 scored similarly.** The paired difference was +0.16 percentage points (95% CI −1.04 to +1.20). This does not establish equivalence.
- **The original 11.96-point drop was not a general pattern.** Across folds, the gap for the same design ranged from −15.79 to +7.89 points. It mostly reflected who was in each group. The original groups still differed by 12.15 points when scored by models that had never seen them.
- **The selected design varied.** Three folds chose the accelerometer at 5 Hz INT8, one chose both sensors at 10 Hz INT8 and in one no design met the rule. No fold chose the original dual-sensor 5 Hz design.

Gaps are validation minus test. These results reuse the original cohort and do not test new devices or energy use.

## Study 3 · Is a gyroscope necessary?

**[Explore studies 3 and 4 ↗](https://medorys.github.io/TinyStride/extensions.html)** · [Methods and full results](extensions/README.md) · [Data tables](results/extensions/)

At 5 Hz we found no benefit. At 10 Hz it raised macro F1 by 2.17 points (95% CI 0.22 to 3.96), mainly on stairs. The accelerometer alone at 5 Hz scored 82.48%, close to the best INT8 design at 83.12%, with 60% fewer MACs.

![Gain from the gyroscope by sampling rate, by activity, and accuracy against computation](docs/gyroscope.png)

**Gyroscope figure.** INT8 models. **a**, Pooled macro F1 with both sensors minus accelerometer only, with the five fold differences. **b**, The same gain by activity. **c**, Pooled macro F1 against computation. Error bars show 95% participant bootstrap intervals. [Figure source](extensions/plot.py)

## Study 4 · What disturbs the models?

We simulated wear and sensor faults on held-out recordings.

- **Watch orientation matters.** A 30° rotation cost 5.2 to 8.7 points and a 90° rotation 25 to 30.
- **The 5 Hz models tolerated noise better than the 20 Hz models.** Their low-pass filter probably explains much of this.
- **INT8 was nearly as stable as FP32.** The largest extra loss was 1.13 points.

![Macro F1 under rotation, noise, offset, missing samples, timing error and window length](docs/robustness.png)

**Robustness figure.** **a–e**, Pooled macro F1 of INT8 models under five simulated disturbances, without retraining. **f**, Networks retrained at 5 Hz for each window length. [Figure source](extensions/plot.py)

These disturbances are simulated. We have not measured power or tested new devices.

## Explore and reproduce

| Goal | Starting point |
|:--|:--|
| Adjust the budget and compare all designs | [Open the live explorer](https://medorys.github.io/TinyStride/) or download [TinyStride.html](TinyStride.html) for offline use. |
| Examine unseen wearers fold by fold | [Five-fold results](https://medorys.github.io/TinyStride/validation.html) · [Protocol and statistics](validation/README.md) |
| Test sensors and disturbances | [Gyroscope and robustness](https://medorys.github.io/TinyStride/extensions.html) · [Protocol and statistics](extensions/README.md) |
| Run the selected model | [Seed 42 model](models/int8/FUSION_5_s42.tflite) · [Input contract](examples/demo.json) · [Inference guide](docs/REPRODUCE.md#run-the-demonstration) |
| Verify the published numbers | [Validation and test replay](docs/REPRODUCE.md#replay-all-138-models) · [Checksums](results/sha256.json) |
| Inspect the methods | [Study protocol](configs/experiments.yaml) · [Analysis notebooks](notebooks/) · [Figure gallery](docs/FIGURES.md) |
| Train from scratch | [Isolated training run](docs/REPRODUCE.md#train-from-scratch) · [Source code](src/) |
| Plan a device experiment | [Board replay and personal recording protocol](firmware/README.md) |

### Repository guide

| Folder | Contents |
|:--|:--|
| [src/](src/) | Signal processing, networks, quantization, metrics and design selection |
| [validation/](validation/) | Study 2 protocol, training, statistics and figure |
| [extensions/](extensions/) | Study 3 and 4 protocol, disturbances, statistics and figures |
| [results/](results/) | Aggregate tables for every study |
| [models/](models/) | The 108 exported models of study 1 |
| [docs/](docs/) | Interactive pages, figures and guides |
| [firmware/](firmware/) | Board replay and personal recording protocol |
| [tests/](tests/) | Checks of the pipeline and the published numbers |

## Research poster

The poster and technical report describe study 1.

**Presenter · Yilin Wang** &nbsp; · &nbsp; [A1 PDF](poster/TinyStride_Yilin_Wang.pdf) · [Editable PowerPoint](poster/TinyStride_Yilin_Wang.pptx)

<a href="poster/TinyStride_Yilin_Wang.pdf"><img src="poster/TinyStride_Yilin_Wang.png?v=english-1" alt="Research poster presented by Yilin Wang" width="460"></a>

## Data and citation

This project builds on the original TinyStride study design and source archive. Cite the software using [CITATION.cff](CITATION.cff) and credit both datasets.

1. Weiss, G. (2019). [WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://doi.org/10.24432/C5HK59). UCI Machine Learning Repository.
2. Reyes-Ortiz, J. et al. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository.

[Data processing and attribution](data/README.md) · [License](LICENSE)
