# Figures and supporting data

Figures 1–10 come from the original single-split study. Figures 11–13 come from the five-fold studies.

[Overview](../README.md) · [Full report](../report/TinyStride_Technical_Report.pdf) · [Reproduction guide](REPRODUCE.md)

## Signal processing

![Study design](../results/figures/fig1_framework.png)

**1 · Study design.** The same participant split and window starts apply to every sampling rate. [Configuration](../configs/experiments.yaml)

![Wrist measurements](../results/figures/fig2_raw_signals.png)

**2 · Example signals.** Red shades show the accelerometer and cyan shades the gyroscope. The three axes of each sensor come from one training participant. These traces illustrate movement patterns. They do not represent population averages.

![Acceleration spectrum](../results/figures/fig3_spectrum.png)

**3 · Frequency content.** Dashed lines mark the Nyquist frequencies after downsampling. Filtering before decimation limits aliasing. The zero-phase filter uses future samples within the recording. Live operation would need a causal alternative.

## Recognition and cost

![Models at 20 Hz](../results/figures/fig4_baselines.png)

**4 · Baselines.** Classical models use 36 features. Size comparisons include different serialization formats. Random forest complexity counts nodes. The MLP reached its iteration limit. [Baseline scores](../results/baselines.csv)

![Sampling experiment](../results/figures/fig5_sampling_rate.png)

**5 · Sampling rate.** The left panel separates the activities. The right panel compares sensor inputs and participant-level intervals. The convolution kernels cover longer physical durations as sampling falls.

![Sensor combinations](../results/figures/fig6_sensor_heatmap.png)

**6 · Sensor inputs.** Each cell reports mean test macro F1 for a floating-point model. These test scores describe performance after model selection. [Design summaries](../results/summary.csv)

![Quantization and storage](../results/figures/fig7_quantization.png)

**7 · Precision.** FP16 stores reduced-precision weights. INT8 uses integer input and output with calibration on training data. Filled points in **b** have a 95% interval that excludes zero. File overhead limits the savings from smaller weights. [Paired changes](../results/contrasts.csv)

![Classification errors](../results/figures/fig8_confusion.png)

**8 · Error structure.** Rows represent true activity. Each row sums to one before rounding. [Window counts](../results/metrics.csv)

![Validation frontier](../results/figures/fig9_pareto.png)

**9 · Design selection.** Outlined points are nondominated across validation F1, file bytes and MAC count. Both panels project the same three-dimensional comparison. The three formats of a design share its MACs and overlap in **a**. The ring identifies the constrained choice and the shading marks designs within the MAC limit and F1 floor. [Selection code](../src/pareto.py)

## Independent replication

![Phone replication](../results/figures/fig10_uci_har.png)

**10 · UCI HAR.** The phone experiment uses the original 128-sample windows at 50 Hz, retraining at each simulated rate. Shaded bars span the three seeds. [Phone scores](../results/uci_har.csv)

## Five-fold studies

![Five-fold validation](assets/validation.png)

**11 · Unseen wearers.** Validation and test scores by fold, scores of 51 held-out participants (one dot each), sampling-rate curves and activity scores. [Methods](../validation/README.md) · [Tables](../results/validation/)

![Gyroscope](assets/gyroscope.png)

**12 · Value of a gyroscope.** Paired gain by sampling rate and activity, and accuracy against computation. Points are filled where the 95% interval excludes zero. [Methods](../extensions/README.md#is-a-gyroscope-necessary) · [Tables](../results/extensions/)

![Robustness](assets/robustness.png)

**13 · Disturbed signals.** Macro F1 under simulated rotation and noise, and after retraining with other window lengths. The table gives the change for all five disturbances. Bold values have a 95% interval that excludes zero. [Methods](../extensions/README.md#how-robust-are-the-models) · [Tables](../results/extensions/)
