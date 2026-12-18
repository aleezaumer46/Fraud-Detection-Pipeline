"""CLI entrypoint for training and evaluating the Fraud Detection Pipeline."""

import argparse
import json

from src.fraud_pipeline.trainer import run_training_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train leak-free SMOTE fraud detection pipelines with GridSearchCV."
    )
    parser.add_argument("--cv-splits", type=int, default=5, help="StratifiedKFold splits (default: 5)")
    parser.add_argument("--rf-estimators", type=int, default=30, help="RandomForest trees (default: 30)")
    parser.add_argument(
        "--rf-max-samples",
        type=float,
        default=0.2,
        help="Subsample ratio per RandomForest tree during SMOTE fit (default: 0.2)",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_training_workflow(
        cv_splits=args.cv_splits,
        random_state=args.random_state,
        rf_estimators=args.rf_estimators,
        rf_max_samples=args.rf_max_samples,
    )
    print("\n=== Fraud Detection Pipeline Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
