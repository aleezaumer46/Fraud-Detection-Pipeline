"""Automated verification tests for the leak-free fraud detection pipeline."""

import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from src.fraud_pipeline.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_transactions,
    split_transactions,
    summarize_class_balance,
)
from src.fraud_pipeline.evaluation import evaluate_majority_baseline
from src.fraud_pipeline.pipelines import (
    build_ensemble_pipeline,
    build_linear_pipeline,
    tune_pipeline,
)


def test_real_dataset_schema_and_imbalance():
    df = load_transactions()
    assert df.shape == (284807, 31)
    assert list(df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert not df.isna().any().any()

    summary = summarize_class_balance(df[TARGET_COLUMN])
    assert summary["fraud_count"] == 492
    assert summary["legitimate_count"] == 284315
    assert 0.15 <= summary["fraud_pct"] <= 0.20


def test_stratified_split_preserves_imbalance_without_leakage():
    df = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(df, test_size=0.2, random_state=42)

    assert len(X_train) + len(X_test) == len(df)
    train_rate = float(y_train.mean())
    test_rate = float(y_test.mean())
    assert abs(train_rate - test_rate) < 0.0002
    assert len(set(X_train.index).intersection(set(X_test.index))) == 0


def test_pipelines_use_imblearn_and_prevent_test_leakage():
    lr_pipe = build_linear_pipeline(random_state=42)
    rf_pipe = build_ensemble_pipeline(random_state=42, n_estimators=20, max_samples=0.8)

    assert isinstance(lr_pipe, ImbPipeline)
    assert isinstance(rf_pipe, ImbPipeline)
    assert "scaler" in lr_pipe.named_steps
    assert "scaler" not in rf_pipe.named_steps
    assert "smote" in lr_pipe.named_steps
    assert "smote" in rf_pipe.named_steps

    # Run a fast stratified GridSearchCV on a real subsample to prove leak-free CV tuning
    df = load_transactions()
    sub_df, _ = train_test_split(
        df,
        train_size=8000,
        stratify=df[TARGET_COLUMN],
        random_state=42,
    )
    X_train, X_test, y_train, y_test = split_transactions(sub_df, test_size=0.25, random_state=42)
    original_test_fraud = int((y_test == 1).sum())

    search = tune_pipeline(
        pipeline=build_linear_pipeline(random_state=42),
        param_grid={"smote__k_neighbors": [3], "classifier__C": [0.1, 1.0]},
        X_train=X_train,
        y_train=y_train,
        cv_splits=2,
        n_jobs=1,
        random_state=42,
    )

    # Untouched test set keeps its real class imbalance
    assert int((y_test == 1).sum()) == original_test_fraud
    probs = search.best_estimator_.predict_proba(X_test)[:, 1]
    preds = search.best_estimator_.predict(X_test)
    assert roc_auc_score(y_test, probs) > 0.90
    assert recall_score(y_test, preds, zero_division=0) > 0.50


def test_majority_baseline_demonstrates_accuracy_trap():
    y_test = pd.Series([0] * 998 + [1] * 2)
    baseline = evaluate_majority_baseline(y_test)
    assert baseline["misleading_accuracy"] == pytest.approx(0.998, abs=1e-6)
    assert baseline["recall"] == 0.0
    assert baseline["precision"] == 0.0
    assert baseline["roc_auc"] == 0.5


def test_streamlit_app_renders_cleanly():
    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception
