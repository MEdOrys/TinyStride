# TinyStride

Across 51 participants, we compared 36 classifiers of five wrist activities that differ in sensors, sampling rate and numerical format. In the original split, a validation rule selected both sensors at 5 Hz with INT8 weights, which uses 75.3% fewer multiply–accumulates (MACs) than the 20 Hz FP32 reference. In five-fold cross-validation this design scored 81.71% macro F1 and the reference 81.55% (difference +0.16 points, 95% CI −1.04 to +1.20). The rule did not select it in any fold. An accelerometer alone at 5 Hz scored 82.48%. A 30° rotation of the watch cost 5.2 to 8.7 points.
