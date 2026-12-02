from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    brier_score_loss,
    classification_report,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "shots_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

FEATURE_COLUMNS = [
    "period",
    "minute",
    "second",
    "position",
    "play_pattern",
    "body_part",
    "shot_type",
    "technique",
    "shot_zone",
    "shot_area",
    "shot_context",
    "under_pressure",
    "first_time",
    "one_on_one",
    "open_goal",
    "follows_dribble",
    "deflected",
    "x",
    "y",
    "distance",
    "angle_degrees",
    "end_z",
    "nearest_defender_distance",
    "nearest_teammate_distance",
    "goalkeeper_distance",
    "defenders_within_5m",
    "teammates_within_5m",
    "is_header",
    "is_left_foot",
    "is_right_foot",
    "is_open_play",
    "is_set_piece",
    "is_counterattack",
]


def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH)
    if frame.empty:
        raise RuntimeError("Shot dataset is empty.")
    return frame


def build_features(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    available_features = [column for column in FEATURE_COLUMNS if column in frame.columns]
    missing_features = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    x = frame[available_features].copy()
    y = frame["is_goal"].astype(int).copy()
    return x, y, available_features, missing_features


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [
        column
        for column in x.columns
        if pd.api.types.is_numeric_dtype(x[column]) or pd.api.types.is_bool_dtype(x[column])
    ]
    categorical_features = [column for column in x.columns if column not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[list[dict], dict[str, Pipeline]]:
    preprocessor = build_preprocessor(x_train)
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
            class_weight="balanced",
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }

    summaries: list[dict] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        probabilities = pipeline.predict_proba(x_test)[:, 1]

        summary = {
            "model": name,
            "accuracy": float(accuracy_score(y_test, predicted)),
            "f1": float(f1_score(y_test, predicted)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "log_loss": float(log_loss(y_test, probabilities)),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
        }
        summaries.append(summary)
        fitted_models[name] = pipeline

    return summaries, fitted_models


def evaluate_baseline(frame: pd.DataFrame, x_test: pd.DataFrame, y_test: pd.Series) -> dict | None:
    if "statsbomb_xg" not in frame.columns:
        return None

    baseline_probabilities = frame.loc[x_test.index, "statsbomb_xg"].astype(float)
    baseline_predictions = (baseline_probabilities >= 0.5).astype(int)
    return {
        "model": "statsbomb_xg",
        "accuracy": float(accuracy_score(y_test, baseline_predictions)),
        "f1": float(f1_score(y_test, baseline_predictions)),
        "roc_auc": float(roc_auc_score(y_test, baseline_probabilities)),
        "log_loss": float(log_loss(y_test, baseline_probabilities)),
        "brier_score": float(brier_score_loss(y_test, baseline_probabilities)),
    }


def save_plots(
    frame: pd.DataFrame,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    best_pipeline: Pipeline,
    best_model_name: str,
    best_probabilities: np.ndarray,
    best_predictions: np.ndarray,
    comparison: pd.DataFrame,
    baseline_metrics: dict | None,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.bar(comparison["model"], comparison["roc_auc"], color=["#1f77b4", "#2ca02c", "#ff7f0e"])
    plt.ylabel("ROC AUC")
    plt.ylim(0.0, 1.0)
    plt.title("Model Comparison for Football Shot Outcome Prediction")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        best_predictions,
        display_labels=["No Goal", "Goal"],
        cmap="Blues",
        values_format="d",
    )
    plt.title(f"Confusion Matrix for {best_model_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, best_probabilities)
    plt.title(f"ROC Curve for {best_model_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=200)
    plt.close()

    prob_true, prob_pred = calibration_curve(y_test, best_probabilities, n_bins=10)
    plt.figure(figsize=(6, 5))
    plt.plot(prob_pred, prob_true, marker="o", label="Model calibration")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Observed Goal Frequency")
    plt.title(f"Calibration Curve for {best_model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "calibration_curve.png", dpi=200)
    plt.close()

    if baseline_metrics is not None:
        baseline_df = pd.DataFrame([baseline_metrics, comparison.iloc[0].to_dict()])
        baseline_df["label"] = ["statsbomb_xg", best_model_name]
        plt.figure(figsize=(7, 5))
        plt.bar(baseline_df["label"], baseline_df["roc_auc"], color=["#7f7f7f", "#1f77b4"])
        plt.ylabel("ROC AUC")
        plt.ylim(0.0, 1.0)
        plt.title("Best Model vs StatsBomb xG")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "baseline_comparison.png", dpi=200)
        plt.close()

    feature_summary = (
        frame.groupby("body_part")["is_goal"]
        .agg(["count", "mean"])
        .rename(columns={"count": "shots", "mean": "goal_rate"})
        .sort_values("shots", ascending=False)
    )
    feature_summary.to_csv(RESULTS_DIR / "feature_summary_by_body_part.csv")

    context_summary = (
        frame.groupby("shot_context")["is_goal"]
        .agg(["count", "mean"])
        .rename(columns={"count": "shots", "mean": "goal_rate"})
        .sort_values("shots", ascending=False)
    )
    context_summary.to_csv(RESULTS_DIR / "feature_summary_by_context.csv")

    permutation_result = permutation_importance(
        best_pipeline,
        x_test,
        y_test,
        n_repeats=15,
        random_state=42,
        scoring="roc_auc",
        n_jobs=1,
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": x_test.columns,
                "importance": permutation_result.importances_mean,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    error_df = x_test.copy()
    error_df["actual_goal"] = y_test.values
    error_df["predicted_goal"] = best_predictions
    error_df["predicted_probability"] = best_probabilities
    error_df["error_type"] = np.where(
        (error_df["actual_goal"] == 0) & (error_df["predicted_goal"] == 1),
        "False Positive",
        np.where(
            (error_df["actual_goal"] == 1) & (error_df["predicted_goal"] == 0),
            "False Negative",
            "Correct",
        ),
    )
    error_df.to_csv(RESULTS_DIR / "error_analysis.csv", index=False)


def main() -> None:
    frame = load_data()
    x, y, available_features, missing_features = build_features(frame)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    summaries, fitted_models = evaluate_models(x_train, x_test, y_train, y_test)
    comparison = pd.DataFrame(summaries).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_model_name = comparison.loc[0, "model"]
    best_pipeline = fitted_models[best_model_name]
    best_predictions = best_pipeline.predict(x_test)
    best_probabilities = best_pipeline.predict_proba(x_test)[:, 1]

    baseline_metrics = evaluate_baseline(frame, x_test, y_test)
    cv_scores = cross_val_score(best_pipeline, x, y, cv=5, scoring="roc_auc", n_jobs=1)

    detail = {
        "best_model": best_model_name,
        "metrics": {
            "accuracy": float(accuracy_score(y_test, best_predictions)),
            "f1": float(f1_score(y_test, best_predictions)),
            "roc_auc": float(roc_auc_score(y_test, best_probabilities)),
            "log_loss": float(log_loss(y_test, best_probabilities)),
            "brier_score": float(brier_score_loss(y_test, best_probabilities)),
        },
        "classification_report": classification_report(y_test, best_predictions, output_dict=True, zero_division=0),
        "test_size": int(len(y_test)),
        "positive_rate_test": float(y_test.mean()),
        "available_features": available_features,
        "missing_optional_features": missing_features,
        "cross_validation": {
            "roc_auc_scores": [float(score) for score in cv_scores],
            "mean_roc_auc": float(cv_scores.mean()),
            "std_roc_auc": float(cv_scores.std()),
        },
        "baseline": baseline_metrics,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    with (RESULTS_DIR / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(detail, handle, indent=2)

    joblib.dump(best_pipeline, RESULTS_DIR / "best_model.joblib")
    save_plots(
        frame=frame,
        x_test=x_test,
        y_test=y_test,
        best_pipeline=best_pipeline,
        best_model_name=best_model_name,
        best_probabilities=best_probabilities,
        best_predictions=best_predictions,
        comparison=comparison,
        baseline_metrics=baseline_metrics,
    )

    print(comparison)
    print("\nBest model:", best_model_name)
    print("Cross-validation ROC-AUC mean:", round(cv_scores.mean(), 4))
    if baseline_metrics is not None:
        print("StatsBomb xG baseline ROC-AUC:", round(baseline_metrics["roc_auc"], 4))


if __name__ == "__main__":
    main()
