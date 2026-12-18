"""End-to-end leak-free training orchestrator for fraud detection pipelines."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.fraud_pipeline.data import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_transactions,
    split_transactions,
    summarize_class_balance,
)
from src.fraud_pipeline.evaluation import (
    evaluate_classifier,
    evaluate_majority_baseline,
    generate_evaluation_charts,
)
from src.fraud_pipeline.pipelines import get_model_specs, tune_pipeline


def _build_heldout_sample(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_fraud: int = 25,
    n_legit: int = 75,
    random_state: int = 42,
) -> pd.DataFrame:
    """Extract a real held-out test subset for interactive verification in the UI."""
    combined = X_test.copy()
    combined[TARGET_COLUMN] = y_test
    fraud_rows = combined[combined[TARGET_COLUMN] == 1]
    legit_rows = combined[combined[TARGET_COLUMN] == 0]

    sampled_fraud = fraud_rows.sample(n=min(n_fraud, len(fraud_rows)), random_state=random_state)
    sampled_legit = legit_rows.sample(n=min(n_legit, len(legit_rows)), random_state=random_state)
    return (
        pd.concat([sampled_fraud, sampled_legit], axis=0)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


def run_training_workflow(
    dataset_path: Path | None = None,
    models_dir: Path | None = None,
    assets_dir: Path | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
    rf_estimators: int = 30,
    rf_max_samples: float | None = 0.2,
) -> dict[str, Any]:
    """Train, tune with GridSearchCV, evaluate on untouched test data, and export artifacts."""
    out_models = models_dir or (PROJECT_ROOT / "models")
    out_assets = assets_dir or (PROJECT_ROOT / "assets")
    out_models.mkdir(parents=True, exist_ok=True)
    out_assets.mkdir(parents=True, exist_ok=True)

    df = load_transactions(dataset_path)
    X_train, X_test, y_train, y_test = split_transactions(df, test_size=0.2, random_state=random_state)

    baseline = evaluate_majority_baseline(y_test)
    specs = get_model_specs(
        random_state=random_state,
        rf_estimators=rf_estimators,
        rf_max_samples=rf_max_samples,
    )

    display_names = {
        "logistic_regression": "Logistic Regression + SMOTE",
        "random_forest": "Random Forest + SMOTE",
    }

    results: dict[str, dict[str, Any]] = {}
    curves_by_model: dict[str, Any] = {}
    best_estimators: dict[str, Any] = {}

    for key, (pipeline, param_grid, outer_jobs) in specs.items():
        search = tune_pipeline(
            pipeline=pipeline,
            param_grid=param_grid,
            X_train=X_train,
            y_train=y_train,
            cv_splits=cv_splits,
            scoring="roc_auc",
            n_jobs=outer_jobs,
            random_state=random_state,
        )
        best_model = search.best_estimator_
        best_estimators[key] = best_model

        metrics, curves = evaluate_classifier(
            model=best_model,
            X_test=X_test,
            y_test=y_test,
            model_name=display_names[key],
        )
        metrics["best_params"] = search.best_params_
        metrics["cv_best_roc_auc"] = round(float(search.best_score_), 4)
        results[key] = metrics
        curves_by_model[key] = curves

        joblib.dump(best_model, out_models / f"{key}_smote.joblib", compress=3)

    best_key = max(
        results.keys(),
        key=lambda k: (results[k]["roc_auc"], results[k]["f1_score"]),
    )
    joblib.dump(best_estimators[best_key], out_models / "best_fraud_pipeline.joblib", compress=3)

    heldout_sample = _build_heldout_sample(X_test, y_test, random_state=random_state)
    heldout_sample[FEATURE_COLUMNS + [TARGET_COLUMN]].to_csv(
        out_models / "sample_test_transactions.csv",
        index=False,
    )

    chart_paths = generate_evaluation_charts(df[TARGET_COLUMN], results, curves_by_model, out_assets)

    summary: dict[str, Any] = {
        "dataset_summary": summarize_class_balance(df[TARGET_COLUMN]),
        "train_summary": summarize_class_balance(y_train),
        "test_summary": summarize_class_balance(y_test),
        "baseline_accuracy_trap": baseline,
        "models": results,
        "best_model_key": best_key,
        "best_model_name": display_names[best_key],
        "charts": [p.name for p in chart_paths],
    }

    with (out_models / "metrics_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    return summary
