# Football Expected Goals Prediction

[<img src="figures/statsbomb-logo.png" alt="Hudl StatsBomb" width="160">](https://github.com/hudl/open-data/tree/master/img)

A Python machine learning pipeline that extracts shot geometry and match context from Hudl StatsBomb events. It compares Logistic Regression, Random Forest and Gradient Boosting for predicting whether a shot becomes a goal.

![Holdout ROC-AUC by model](figures/holdout-roc-auc.png)

## Reproduced results

The local reproduction processed **2,478 shots across 102 event files**. Gradient Boosting reached **0.8504 ROC-AUC** and **0.0891 Brier score** on the shot-level holdout. The [modeling notebook](notebooks/football_xg_prototype.ipynb) executed all **21 code cells**. See the [verification record](VERIFICATION.md).

## Reproduce with authorized inputs

1. Review the [Hudl StatsBomb public data agreement](https://github.com/hudl/open-data/blob/master/LICENSE.pdf), then obtain files directly from [Hudl StatsBomb Open Data](https://github.com/hudl/open-data). Put authorized numeric event JSON files in `data/events/`. Matching the historical results requires the original 102-file selection.
2. From the repository root, install `requirements.txt` in a Python virtual environment.
3. Run `python src/build_shot_dataset.py` and `python src/train_xg_model.py`.
4. Launch Jupyter from the root and execute the notebook. It reads the generated `data/shots_dataset.csv`.

Data and analysis attribution goes to [Hudl StatsBomb](https://github.com/hudl/open-data). The linked provider logo is used for attribution. The public edition carries code and aggregate evaluation figures. Event files, per-shot rows, model binaries and saved notebook outputs stay local.

## Evaluation limits

The experiment uses a stratified shot-level split. Shots from a match can appear in both partitions and the holdout informed model selection. A grouped match split and a separate final test set would better estimate generalization to unseen matches.

## Technical walkthrough

![Architecture and verification diagram](docs/architecture.png)

[Read the implementation and verification notes](docs/technical-notes.md).

## Academic report excerpts

The [selected original report pages](docs/academic-report-excerpts.pdf) cover data preparation, feature engineering, model comparison and error analysis. The report preserves the historical discussion. Use the [verification record](VERIFICATION.md) for the separately reproduced scores and evaluation limitations.
