# Validation beyond the public benchmarks

## Personal trials

Use a wrist-worn device with a documented axis convention. Keep placement fixed. Save separate uniformly sampled 20 Hz CSVs with the exact header `ax,ay,az,gx,gy,gz` in m/s² including gravity and rad/s. Omit timestamps only after checking gaps and alignment. Do not join different activities. Keep identifiable data private.

Record three trials of each activity, 120 s each except stairs at 60 s, for 27 minutes total. Record only where safe. Name files Walking_1.csv, Jogging_1.csv, Stairs_1.csv, Sitting_1.csv, Standing_1.csv, and repeat with 2 and 3. Save under private_trials/ and run from the repository root.

```bash
python -m scripts.predict --hz 20 private_trials/*.csv
```

The script uses non-overlapping five-second windows and ignores the final partial window. Report the confusion matrix, per-trial errors, sample placement and any missing trials. One participant cannot establish generalization. Phone-in-pocket evaluations should be reported separately.

## Board replay

Run `python data/download_data.py` then `python -m scripts.make_examples` from the project root to build the header locally. The generated C++ header embeds the seed-42 model, five prequantized input windows and expected output bytes. The header was host-compiled. The sketch requires an Arduino-compatible TensorFlow Lite Micro port providing AllOpsResolver and MicroInterpreter. Library versions vary. Board compilation, tensor allocation, latency and current remain unverified.

Open firmware.ino in its folder, build for the chosen board, and monitor serial at 115200. Record firmware size, static RAM, board, clock, library version and compiler settings. The 64 KiB arena is a provisional allocation. Check all five predictions and investigate nonzero output differences. Each timed batch uses 100 invocations after one warmup. The timer excludes sensing and preprocessing.

For energy, measure supply voltage and current synchronized to each batch. Integrate V(t)I(t) over the batch and divide by 100. Report idle subtraction separately and repeat with the reference model on the same board before comparing. A live implementation also needs a causal filter and separate sensor-power measurements.
