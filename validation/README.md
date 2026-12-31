# Five-fold participant validation

[Interactive figures](https://medorys.github.io/TinyStride/validation.html) · [Aggregate data](../results/validation/) · [Original study](../README.md)

The original split gave the 5 Hz INT8 model a validation macro F1 of 92.77% and a test macro F1 of 80.81%. The 11.96 percentage point gap came from two different groups of eight people. We examined how performance varies when each of the 51 WISDM participants serves as a held-out wearer once.

## Results

All 180 networks and 540 test evaluations are complete. Each of the 51 participants was held out once. Scores are macro F1 averaged over three training seeds. Gaps are validation minus test.

![Validation and test scores by fold, participant scores, sampling-rate curves and activity scores](../docs/assets/validation.png)

**Figure 1 | The validation–test gap changes sign across participant groups.** **a**, Validation and test macro F1 of the 5 Hz INT8 dual-sensor design in each fold, with the signed gap in percentage points. The original single split is a separate experiment. **b**, Macro F1 of the 51 held-out participants for the same design, one dot each, stacked in bins of five points. **c**, Pooled out-of-fold macro F1 of the INT8 exports. Shaded bars show 95% participant bootstrap intervals (2,000 resamples). **d**, Pooled F1 by activity for the reference and the 5 Hz INT8 design.

### Design chosen in each fold

| Fold | Train / val / test people | Eligible of 36 | Selected design | Validation F1 | Test F1 | Gap (pp) |
|:--|:--:|--:|:--|--:|--:|--:|
| 1 | 33 / 8 / 10 | 3 | Both sensors · 10 Hz INT8 | 78.14% | 82.80% | −4.66 |
| 2 | 33 / 8 / 10 | 18 | Accelerometer · 5 Hz INT8 | 80.34% | 81.28% | −0.94 |
| 3 | 32 / 8 / 11 | 12 | Accelerometer · 5 Hz INT8 | 90.38% | 84.15% | +6.23 |
| 4 | 33 / 8 / 10 | 12 | Accelerometer · 5 Hz INT8 | 81.58% | 81.46% | +0.12 |
| 5 | 33 / 8 / 10 | 0 | None | — | — | — |

No design passed the rule in fold 5. The protocol therefore gives no pooled estimate for the selection procedure. The dual-sensor 5 Hz design from the original study was not selected in any fold.

### Fixed designs

| Fold | 5 Hz INT8 validation | 5 Hz INT8 test | Gap (pp) | 20 Hz FP32 validation | 20 Hz FP32 test | Gap (pp) |
|:--|--:|--:|--:|--:|--:|--:|
| 1 | 73.69% | 80.32% | −6.64 | 78.00% | 81.50% | −3.49 |
| 2 | 77.44% | 76.17% | +1.27 | 78.58% | 77.46% | +1.12 |
| 3 | 91.27% | 83.38% | +7.89 | 91.90% | 82.26% | +9.64 |
| 4 | 83.98% | 81.01% | +2.97 | 82.18% | 79.88% | +2.30 |
| 5 | 71.83% | 87.62% | −15.79 | 75.09% | 86.34% | −11.25 |

| Both sensors | Pooled macro F1 (95% CI) | Test F1, mean ± SD of folds | Gap, mean ± SD (pp) | Participant median (IQR) | 10th–90th percentile |
|:--|--:|--:|--:|--:|--:|
| 20 Hz FP32 | 81.55% (77.90–84.99) | 81.49 ± 3.28% | −0.34 ± 7.71 | 84.17% (74.87–90.53) | 59.24–93.67% |
| 5 Hz INT8 | 81.71% (77.60–85.32) | 81.70 ± 4.21% | −2.06 ± 9.29 | 86.31% (71.17–91.81) | 57.39–95.13% |

The paired difference, 5 Hz INT8 minus 20 Hz FP32, was **+0.16 percentage points (95% CI −1.04 to +1.20)**. The 5 Hz design scored higher for 27 participants and lower for 24. The interval includes zero. We set no equivalence margin, so this does not establish equivalence. The 5 Hz design uses 75.3% fewer MACs.

| Activity | 20 Hz FP32 | 5 Hz INT8 |
|:--|--:|--:|
| Walking | 75.27% | 77.22% |
| Jogging | 95.82% | 92.31% |
| Stairs | 74.78% | 74.46% |
| Sitting | 80.81% | 82.26% |
| Standing | 81.07% | 82.28% |

### Was the original 11.96-point gap a general pattern?

No. For the same design, the five gaps ranged from −15.79 to +7.89 points and averaged −2.06. Gaps of either sign can be large when eight people form the validation group.

The original gap mostly followed the people in each group. We rescored the original eight validation and eight test participants with the cross-validation models that had never seen them. The validation group scored 89.23% and the test group 77.08%, a gap of 12.15 points. In 10,000 random draws of two disjoint groups of eight, the scores differed by at least 11.96 points in 10.5% of draws. This analysis was added after the results were known and is descriptive.

## Study design

1. **Group by participant.** We retained the original 17,329 five-second wrist windows, including their 50% overlap. GroupKFold assigns entire participants to five outer test folds, balancing window counts. The remaining participants are permuted with NumPy seed 2027 plus the one-based fold number. Eight are reserved for validation and the rest for training. Every design and training seed uses the same groups within a fold. No participant occurs in more than one role within a fold.
2. **Refit in each fold.** We estimate channel means and standard deviations on training windows. For each sensor set, rate and seed, we initialize a new 1D CNN, train with Adam for up to 50 epochs and restore the best validation-loss weights after seven epochs without improvement or at the epoch limit. Each trained network yields FP32, FP16 and INT8 exports. INT8 calibration draws 60 training windows from each of five activities. No held-out test window enters normalization, calibration or early stopping.
3. **Lock the choice.** The validation threshold is the three-seed mean macro F1 of the 20 Hz FP32 dual-sensor reference minus 0.02. We require at most 32 KiB and 100,000 MACs per window. Among eligible designs we minimize MACs, then maximum file size across seeds, then maximize mean validation F1. The decision is written before testing. If no design passes, we report no selection for that fold and omit a pooled selection estimate.
4. **Evaluate each export.** Five folds × three sensor sets × four sampling rates × three training seeds (42, 123, 2027) give 180 fits. Three export formats per fit give **540 test evaluations**. The fixed 5 Hz INT8 dual-sensor configuration was identified in the original study. Its five-fold results and those of the fold-specific selection procedure answer different questions.

## Statistical analysis

- **Pooled macro F1.** Within each seed we sum the five test confusion matrices, compute F1 for each activity and average the five values. We report the mean over seeds. Frequent contributors supply more windows. The unweighted mean and sample SD of five fold scores are separate summaries.
- **Individual macro F1.** We average class F1 over activities with at least one true example for that person, then average across seeds. Each participant contributes one score. The released histogram uses five-point bins, including the right boundary only for the final bin.
- **Intervals.** We draw 51 participants with replacement 2,000 times using NumPy seed 0. Each resample retains the participant’s complete test predictions and is shared across all seeds and designs. We recompute the pooled statistic or paired difference for every draw and report the 2.5th and 97.5th percentiles.
- **Gap analysis.** [gap.py](gap.py) rescores the original validation and test participants with out-of-fold predictions and compares 10,000 pairs of disjoint random groups of eight (NumPy seed 0). It was added after the results were known and does not alter any selection.
- **Scope.** These intervals condition on the fitted models and folds. They omit uncertainty from choosing another partition or retraining. Training sets overlap across folds, so the five folds and the 540 evaluations are not independent observations. This is internal validation on a previously studied cohort. It cannot establish equivalence, external validity or measured energy savings.

## Reproduction

From the repository root, install the [pinned dependencies](../requirements.txt) and follow the [data attribution and access instructions](../data/README.md). The download script also prepares the original study’s phone dataset. Only WISDM wrist windows enter this analysis.

```bash
python data/download_data.py
python -m scripts.prepare
JOBS=2 bash validation/run.sh
python -m pytest -q
```

Use a fresh checkout for a new analysis. To resume interrupted training with unchanged inputs, versions, code and configuration, run `RESUME=1 JOBS=2 bash validation/run.sh`. The script reuses completed validation exports and recomputes all test scores. The local directory `runs/cv/` contains models and participant-level confusion matrices and stays out of version control. File hashes refer to the original run and may vary across environments.

To rebuild the figure and interactive page from the published aggregate tables, run `python -m validation.plot` and `python -m validation.web`. The page works offline once downloaded.

## Tables

| File | Contents |
|:--|:--|
| [core_runs.csv](../results/validation/core_runs.csv) | Fold, configuration, seed, epochs, sizes, scores and SHA-256 of each export |
| [folds.csv](../results/validation/folds.csv) | Window counts, test participant counts, validation floors, eligibility, selections and fixed comparisons |
| [designs.csv](../results/validation/designs.csv) | Pooled estimates, fold variation, validation gaps and seed variation for 36 designs |
| [participants.csv](../results/validation/participants.csv) | Individual score quantiles and pooled estimates |
| [histogram.csv](../results/validation/histogram.csv) | Counts by individual score interval |
| [paired.csv](../results/validation/paired.csv) | Paired changes relative to the reference |
| [gap.csv](../results/validation/gap.csv) | Original gap, the same groups rescored out of fold, and gaps between random groups of eight |
| [confusion.csv](../results/validation/confusion.csv) | Pooled window counts by true and predicted activity, summed over seeds |
| [activities.csv](../results/validation/activities.csv) | Pooled per-activity F1 |

Scores and differences in the CSVs are proportions. Multiply a difference by 100 to express it in percentage points. The single-split explorer keeps the original 35 / 8 / 8 cohort. The poster and technical report cover both.
