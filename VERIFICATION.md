# Reproduction record

[<img src="figures/statsbomb-logo.png" alt="Hudl StatsBomb" width="160">](https://github.com/hudl/open-data/tree/master/img)

The original pipeline was run on macOS arm64 with Python 3.10.13, pandas 2.3.3 and scikit-learn 1.7.2. The portfolio builder assigned match IDs from numeric filenames. The input selection and model settings were retained.

| Check | Result |
| --- | ---: |
| Event files | 102 |
| Extracted shots | 2,478 |
| Notebook code cells executed | 21 of 21 |
| Gradient Boosting holdout ROC-AUC | 0.850369 |
| Gradient Boosting holdout Brier score | 0.089094 |
| Random Forest holdout ROC-AUC | 0.760272 |
| Logistic Regression holdout ROC-AUC | 0.736473 |

Analysis uses [Hudl StatsBomb Open Data](https://github.com/hudl/open-data) under its [public data agreement](https://github.com/hudl/open-data/blob/master/LICENSE.pdf). Only aggregate results are shown.
