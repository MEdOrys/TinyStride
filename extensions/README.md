# Gyroscope necessity and sensor robustness

[Interactive results](https://medorys.github.io/TinyStride/extensions.html) · [Data tables](../results/extensions/) · [Five-fold study](../validation/README.md) · [Project overview](../README.md)

Both studies build on the [five-fold participant validation](../validation/README.md). Every score comes from people the model never saw. Scores are pooled macro F1 averaged over three training seeds, with 95% intervals from 2,000 paired participant bootstrap samples.

## Is a gyroscope necessary?

**At 5 Hz we found no benefit. At 10 Hz it helped, mainly on stairs.**

![Gain from the gyroscope by sampling rate, by activity, and accuracy against computation](../docs/assets/gyroscope.png)

**Figure 1 | The value of a gyroscope depends on the sampling rate.** All panels show INT8 models. **a**, Pooled macro F1 with both sensors minus accelerometer only, with the five fold differences. **b**, The same gain by activity at 5 and 10 Hz. **c**, Pooled macro F1 against computation, on a logarithmic scale. Shaded bars show 95% participant bootstrap intervals. Points in **a** and **b** are filled where the interval excludes zero.

| Rate, INT8 | Accelerometer | Both sensors | Gain (pp, 95% CI) | People better / worse | MACs, accelerometer / both |
|:--|--:|--:|--:|--:|--:|
| 2 Hz | 70.52% | 72.84% | +2.32 (+0.31 to +4.41) | 31 / 20 | 10,672 / 13,072 |
| 5 Hz | 82.48% | 81.71% | −0.77 (−2.73 to +0.97) | 25 / 26 | 25,024 / 31,024 |
| 10 Hz | 80.95% | 83.12% | +2.17 (+0.22 to +3.96) | 31 / 20 | 50,992 / 62,992 |
| 20 Hz | 80.10% | 81.69% | +1.59 (−0.49 to +3.75) | 30 / 21 | 101,392 / 125,392 |

- **Best against cheapest.** Both sensors at 10 Hz gave the highest INT8 score, 83.12%. The accelerometer alone at 5 Hz scored 82.48% with 60% fewer MACs. The difference was +0.64 points (−0.88 to +2.22).
- **Where it helped.** At 10 Hz the gyroscope raised stair F1 by 7.18 points (3.46 to 11.14). Jogging F1 fell by 1.37 points (0.06 to 3.19).
- **Stability.** At 10 Hz the gain was positive in four of five folds. At 5 Hz it was positive in one.
- **Sensor power.** The gyroscope’s own current is likely to cost more than the extra computation. One wearable sensor, the Bosch BMI270, is rated at 10 µA for the accelerometer alone and 420 µA with the gyroscope, both in low-power mode at 25 Hz ([datasheet, Table 1](https://cdn.sparkfun.com/assets/5/c/0/0/d/bst-bmi270-ds000.pdf)). This is a datasheet example. We did not measure power, and WISDM used a different device.

For these five activities, an accelerometer at 5 Hz is a reasonable default when energy is scarce. A gyroscope is worth testing when stair recognition matters.

## How robust are the models?

We disturbed the held-out recordings and scored the existing models without retraining. This covers 28 disturbed conditions and one undisturbed check for eight designs, or 3,480 evaluations. The undisturbed check reproduced the five-fold confusion matrices exactly.

![Macro F1 under rotation, noise and other window lengths, with a table of losses for all five disturbances](../docs/assets/robustness.png)

**Figure 2 | Rotation causes the clearest losses, and 5 Hz models tolerate noise better.** INT8 models. **a**, **b**, Pooled macro F1 under rotation and noise. Rotation scores average three device axes. **c**, Networks retrained at 5 Hz for each window length, on a different vertical scale. Shaded bars show 95% participant bootstrap intervals. **d**, Change from the undisturbed score at every level, in percentage points. Bold values have a 95% interval that excludes zero. Noise and offset are relative to the channel SD and timing error to the 50 ms sampling period.

| Change in macro F1, INT8 (pp) | Accelerometer, 5 Hz | Accelerometer, 20 Hz | Both, 5 Hz | Both, 20 Hz |
|:--|--:|--:|--:|--:|
| Rotation 15° | −2.90 | −1.63 | −1.43 | −1.41 |
| Rotation 30° | −8.69 | −7.05 | −5.21 | −6.30 |
| Rotation 90° | −29.14 | −24.66 | −27.04 | −30.14 |
| Noise 10% | −0.19 | −1.80 | −0.05 | −0.78 |
| Noise 20% | −1.21 | −20.13 | −0.47 | −9.92 |
| Noise 50% | −27.16 | −44.87 | −13.57 | −42.29 |
| Offset 20% | −1.97 | −2.01 | −2.76 | −2.85 |
| Offset 50% | −12.83 | −11.48 | −13.25 | −19.16 |
| Missing 20% | −0.29 | −0.51 | −0.27 | −0.46 |
| Timing error ±40% | −0.08 | −0.29 | −0.03 | −0.33 |

**Does watch orientation matter?** Yes. A 15° turn cost 1.4 to 2.9 points, 30° cost 5.2 to 8.7 and 90° cost 25 to 30. At 5 Hz, adding the gyroscope reduced the loss at 30° by 3.48 points (2.16 to 4.81).

**Are low-rate models more sensitive to noise?** No. With noise at 20% of each channel’s SD, the 5 Hz INT8 models lost 18.92 points less than the 20 Hz models with the accelerometer (16.05 to 21.63) and 9.45 points less with both sensors (7.59 to 11.39). The 5 Hz pipeline applies a low-pass filter before downsampling and the 20 Hz pipeline does not. The filter probably explains much of this advantage, and we did not separate its effect from the rate.

**Does INT8 reduce stability?** Very little. Across 80 comparisons with FP32, the largest extra loss was 1.13 points (0.84 to 1.44), for both sensors at 20 Hz with 20% noise. At 5 Hz it never exceeded 0.37 points.

**Missing samples and timing error** changed scores by at most 0.51 points at every level tested. Samples were dropped independently, so these results do not cover long dropouts.

### Window length

| Window, 5 Hz INT8 | Accelerometer | Change from 5 s (pp, 95% CI) | Both sensors | Change from 5 s (pp, 95% CI) |
|:--|--:|--:|--:|--:|
| 1 s | 75.89% | −6.58 (−7.91 to −5.43) | 77.56% | −4.15 (−5.20 to −3.08) |
| 2 s | 79.30% | −3.18 (−4.40 to −2.13) | 80.56% | −1.15 (−2.32 to +0.18) |
| 3 s | 79.74% | −2.74 (−3.94 to −1.66) | 81.27% | −0.44 (−1.49 to +0.67) |
| 5 s | 82.48% | — | 81.71% | — |
| 10 s | 81.13% | −1.34 (−3.65 to +0.65) | 83.34% | +1.63 (+0.48 to +2.75) |

Windows shorter than 5 s lowered accelerometer scores. With both sensors, 2 s and 3 s windows were close to 5 s, and 10 s scored higher. Longer windows delay each decision. Computation per second stays similar because fewer windows are processed.

## Methods

1. **Order of work.** Disturbance levels, designs and window lengths were written in [protocol.py](protocol.py) before any extension result was computed. The comparison of the best and cheapest designs was added after the matched gyroscope results were known.
2. **Gyroscope.** We compared designs with the same rate, format, seed and fold. No network was retrained.
3. **Disturbances.** Each acts on the aligned 20 Hz recording before filtering and downsampling. The same random draws apply to every design, with a new draw for each training seed. Normalization uses the undisturbed training data.

| Disturbance | Definition | Levels |
|:--|:--|:--|
| Rotation | Both sensors turn together about one device axis. Direction is random for each person | 15°, 30°, 45°, 90° for x, y and z |
| Noise | Independent Gaussian noise per sample and channel | 5, 10, 20, 50% of channel SD |
| Offset | One constant shift per person and channel with a random sign | 5, 10, 20, 50% of channel SD |
| Missing samples | Random samples removed from both sensors, then linearly interpolated | 1, 5, 10, 20% |
| Timing error | Uniform error in the time of each sample | ±10, 20, 30, 40% of 50 ms |

Channel SDs were 4.9 to 7.4 m/s² and 1.4 to 1.7 rad/s. Noise at 20% therefore means about 1 to 1.5 m/s², far above the electronic noise of a working sensor.

4. **Window length.** We retrained the 5 Hz networks for 1, 2, 3 and 10 s windows with the same folds, seeds, architecture and training settings. This added 120 networks and 240 exports. Five-second results come from the five-fold study. Longer windows give fewer test windows, so the scores do not cover identical samples.

**Limits.** The disturbances are simulated. The fold models and folds stay fixed in the intervals, which are not adjusted for the number of comparisons. The study covers five activities in one cohort.

## Reproduction

Complete the [five-fold study](../validation/README.md#reproduction) first, then run:

```bash
bash extensions/run.sh
python -m pytest -q
```

The script keeps finished work, so it can be restarted. Participant-level matrices stay in `runs/ext/` and out of version control. The window-length networks are scored and not saved.

| File | Contents |
|:--|:--|
| [gyroscope.csv](../results/extensions/gyroscope.csv) | Paired gain at each rate and format, with cost |
| [gyroscope_activities.csv](../results/extensions/gyroscope_activities.csv) | INT8 gain by activity |
| [gyroscope_folds.csv](../results/extensions/gyroscope_folds.csv) | INT8 gain by fold |
| [gyroscope_tradeoff.csv](../results/extensions/gyroscope_tradeoff.csv) | Each INT8 design against the accelerometer at 5 Hz |
| [robustness.csv](../results/extensions/robustness.csv) | Scores and changes for each disturbance and design |
| [robustness_contrasts.csv](../results/extensions/robustness_contrasts.csv) | Differences in loss between rates, formats and sensors |
| [windows.csv](../results/extensions/windows.csv) | Scores and cost by window length |
