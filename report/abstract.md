# TinyStride

How much wrist motion data does a five-class classifier need? Across 51 participants, we compared 36 designs under three training seeds. A validation rule selected FUSION / 5 Hz / INT8. It used 31,024 multiply-accumulates (MACs) per window, 75.3% fewer than the 20 Hz dual-sensor FP32 reference. Mean test macro F1 was 0.808 versus 0.802. The paired 95% interval for the difference was [-0.015, +0.031]. Resource figures describe computation and storage. On-device power remains unmeasured.
