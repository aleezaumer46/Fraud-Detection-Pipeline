"""Leak-free supervised fraud detection pipeline package."""

from src.fraud_pipeline.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_transactions,
    resolve_dataset_path,
    split_transactions,
    summarize_class_balance,
)
from src.fraud_pipeline.evaluation import (
    evaluate_classifier,
    evaluate_majority_baseline,
    generate_evaluation_charts,
)
from src.fraud_pipeline.pipelines import (
    build_ensemble_pipeline,
    build_linear_pipeline,
    get_model_specs,
    tune_pipeline,
)

__all__ = [
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "load_transactions",
    "resolve_dataset_path",
    "split_transactions",
    "summarize_class_balance",
    "evaluate_classifier",
    "evaluate_majority_baseline",
    "generate_evaluation_charts",
    "build_ensemble_pipeline",
    "build_linear_pipeline",
    "get_model_specs",
    "tune_pipeline",
]
