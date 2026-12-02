# Reproducing the football xG experiment

## Data and evaluation

Place authorized numeric match-event JSON files in `data/events/`. The builder derives each match ID from its filename, then writes shot features. The training script uses a stratified shot-level split and compares three candidate classifiers. A match can contribute shots to both split partitions, so that evaluation does not establish generalization to unseen matches.

To reproduce the archived metric, use the same 102 authorized event files used in the local experiment. Smaller or different match selections can produce different metrics. The processed records, saved estimators and notebook outputs are generated locally.

| Archived result | Value |
| --- | ---: |
| Shots | 2,478 |
| Gradient Boosting holdout ROC-AUC | 0.8504 |
| Gradient Boosting holdout Brier score | 0.0891 |
| Executed notebook code cells | 21 |

[<img src="../figures/statsbomb-logo.png" alt="Hudl StatsBomb" width="160">](https://github.com/hudl/open-data/tree/master/img)

Football event data and derived aggregate analysis are attributed to Hudl StatsBomb. Use the provider’s distribution and attribution requirements when sharing outputs. [Hudl StatsBomb Open Data](https://github.com/hudl/open-data)
