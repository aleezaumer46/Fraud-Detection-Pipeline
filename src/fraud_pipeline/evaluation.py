"""Imbalance-aware evaluation metrics and diagnostic visualizations."""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_majority_baseline(y_test: pd.Series) -> dict[str, Any]:
    """Quantify why predicting 'Legitimate' for every transaction fails despite ~99.8% accuracy."""
    y_pred = np.zeros(len(y_test), dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "model": "Majority Baseline (Accuracy Trap)",
        "misleading_accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "roc_auc": 0.5,
        "pr_auc": round(float(y_test.mean()), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_classifier(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion counts on untouched test data."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_prob)

    metrics = {
        "model": model_name,
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "misleading_accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    curves = {
        "fpr": fpr,
        "tpr": tpr,
        "pr_precision": pr_precision,
        "pr_recall": pr_recall,
    }
    return metrics, curves


def generate_evaluation_charts(
    y_full: pd.Series,
    results: dict[str, dict[str, Any]],
    curves_by_model: dict[str, dict[str, np.ndarray]],
    assets_dir: Path,
) -> list[Path]:
    """Render class imbalance, ROC/PR curve comparison, and confusion matrix charts."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    # 1. Class Imbalance & Accuracy Trap chart
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    counts = y_full.value_counts().sort_index()
    labels = ["Legitimate (Class 0)", "Fraudulent (Class 1)"]
    colors = ["#2b8a88", "#e85d44"]
    bars = ax.bar(labels, [int(counts.get(0, 0)), int(counts.get(1, 0))], color=colors, width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Transaction Count (Log Scale)")
    ax.set_title("Extreme Class Imbalance: 99.83% Legitimate vs 0.17% Fraudulent")
    for bar, val in zip(bars, [int(counts.get(0, 0)), int(counts.get(1, 0))]):
        pct = val / len(y_full) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(100, len(y_full) * 3)
    fig.tight_layout()
    imbalance_path = assets_dir / "class_imbalance.png"
    fig.savefig(imbalance_path)
    plt.close(fig)
    saved_paths.append(imbalance_path)

    # 2. ROC & Precision-Recall curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    palette = {"logistic_regression": "#2563eb", "random_forest": "#d97706"}
    titles = {"logistic_regression": "Logistic Regression + SMOTE", "random_forest": "Random Forest + SMOTE"}

    for key, curve in curves_by_model.items():
        m = results[key]
        color = palette.get(key, "#334155")
        label_name = titles.get(key, key)
        axes[0].plot(
            curve["fpr"],
            curve["tpr"],
            color=color,
            lw=2.2,
            label=f"{label_name} (AUC = {m['roc_auc']:.4f})",
        )
        axes[1].plot(
            curve["pr_recall"],
            curve["pr_precision"],
            color=color,
            lw=2.2,
            label=f"{label_name} (PR-AUC = {m['pr_auc']:.4f})",
        )

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Guess (0.5000)")
    axes[0].set_title("ROC Curve Comparison (Untouched Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=9)

    axes[1].set_title("Precision-Recall Curve Comparison")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    curves_path = assets_dir / "roc_pr_curves.png"
    fig.savefig(curves_path)
    plt.close(fig)
    saved_paths.append(curves_path)

    # 3. Confusion matrices side by side
    model_keys = list(results.keys())
    fig, axes = plt.subplots(1, len(model_keys), figsize=(6 * len(model_keys), 4.6), dpi=150)
    if len(model_keys) == 1:
        axes = [axes]
    for ax, key in zip(axes, model_keys):
        cm = results[key]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["Actual Legit", "Actual Fraud"],
            ax=ax,
        )
        ax.set_title(
            f"{titles.get(key, key)}\n"
            f"Precision={results[key]['precision']:.3f} | Recall={results[key]['recall']:.3f}"
        )

    fig.tight_layout()
    cm_path = assets_dir / "confusion_matrices.png"
    fig.savefig(cm_path)
    plt.close(fig)
    saved_paths.append(cm_path)

    return saved_paths
