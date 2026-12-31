# Data

Raw data are not redistributed here. `python data/download_data.py` fetches both
sets from the UCI Machine Learning Repository into `data/raw/`:

- WISDM Smartphone and Smartwatch Activity and Biometrics (UCI id 507)
- Human Activity Recognition Using Smartphones (UCI id 240)

If you already have the zips: `python data/download_data.py wisdm=PATH uci_har=PATH`.
Check each dataset's page for its licence and citation.

- G. Weiss (2019), [WISDM Smartphone and Smartwatch Activity and Biometrics Dataset](https://doi.org/10.24432/C5HK59), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The locally generated CSV excerpts, example traces and fixed firmware inputs derive from aligned WISDM wrist data. Changes include interpolation, filtering, decimation and, for the firmware, normalization and quantization.
- J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra (2013), [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K), UCI Machine Learning Repository. See the original data terms. No raw phone recordings are included.

The download script skips existing dataset directories. If an interrupted download leaves an incomplete folder, move it aside before retrying.
