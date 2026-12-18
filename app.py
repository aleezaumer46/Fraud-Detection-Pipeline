"""Local Streamlit dashboard for fraud detection evaluation and scoring."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.fraud_pipeline.data import FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN

MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
METRICS_PATH = MODELS_DIR / "metrics_summary.json"
BEST_MODEL_PATH = MODELS_DIR / "best_fraud_pipeline.joblib"
SAMPLE_TEST_PATH = MODELS_DIR / "sample_test_transactions.csv"


st.set_page_config(
    page_title="Fraud Detection Pipeline",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_trained_pipeline(model_path: Path):
    return joblib.load(model_path)


def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> None:
    st.title("Supervised Fraud Detection Pipeline")
    st.caption(
        "Leak-free SMOTE + Scikit-Learn / Imbalanced-Learn classification evaluated strictly "
        "on Precision, Recall, F1-Score, ROC-AUC, and PR-AUC."
    )

    metrics = load_metrics()
    if metrics is None or not BEST_MODEL_PATH.exists():
        st.warning(
            "Trained model artifacts were not found yet. Run `python train.py` locally first "
            "to train the SMOTE pipelines and generate evaluation artifacts."
        )
        return

    ds_info = metrics["dataset_summary"]
    best_key = metrics["best_model_key"]
    best_metrics = metrics["models"][best_key]
    baseline = metrics["baseline_accuracy_trap"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{ds_info['total']:,}")
    col2.metric("Fraud Rate", f"{ds_info['fraud_pct']:.2f}%", f"{ds_info['fraud_count']} cases")
    col3.metric(f"Best ROC-AUC ({metrics['best_model_name']})", f"{best_metrics['roc_auc']:.4f}")
    col4.metric(
        "Accuracy Trap Recall (Majority Class)",
        f"{baseline['recall']:.2%}",
        f"Accuracy={baseline['misleading_accuracy']:.2%} (0 frauds caught)",
        delta_color="inverse",
    )

    tab_eval, tab_score = st.tabs(["Model Evaluation & Metrics", "Score Held-Out Transactions"])

    with tab_eval:
        st.subheader("Untouched Test Set Comparison (20% Stratified Split)")
        rows = [
            {
                "Model": baseline["model"],
                "Precision": baseline["precision"],
                "Recall": baseline["recall"],
                "F1-Score": baseline["f1_score"],
                "ROC-AUC": baseline["roc_auc"],
                "PR-AUC": baseline["pr_auc"],
                "TP": baseline["confusion_matrix"]["tp"],
                "FP": baseline["confusion_matrix"]["fp"],
                "FN": baseline["confusion_matrix"]["fn"],
            }
        ]
        for key, item in metrics["models"].items():
            cm = item["confusion_matrix"]
            rows.append(
                {
                    "Model": item["model"],
                    "Precision": item["precision"],
                    "Recall": item["recall"],
                    "F1-Score": item["f1_score"],
                    "ROC-AUC": item["roc_auc"],
                    "PR-AUC": item["pr_auc"],
                    "TP": cm["tp"],
                    "FP": cm["fp"],
                    "FN": cm["fn"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        if (ASSETS_DIR / "roc_pr_curves.png").exists():
            c1.image(str(ASSETS_DIR / "roc_pr_curves.png"), caption="ROC & Precision-Recall Curves")
        if (ASSETS_DIR / "confusion_matrices.png").exists():
            c2.image(str(ASSETS_DIR / "confusion_matrices.png"), caption="Test Set Confusion Matrices")
        if (ASSETS_DIR / "class_imbalance.png").exists():
            st.image(str(ASSETS_DIR / "class_imbalance.png"), caption="Extreme Class Imbalance", width=650)

    with tab_score:
        st.subheader("Inspect & Score Real Held-Out Test Transactions")
        model = load_trained_pipeline(BEST_MODEL_PATH)
        threshold = st.slider("Fraud Alert Probability Threshold", 0.10, 0.95, 0.50, 0.05)

        if SAMPLE_TEST_PATH.exists():
            sample_df = pd.read_csv(SAMPLE_TEST_PATH)
            filter_choice = st.radio(
                "Filter held-out sample pool",
                ["All Samples", "Actual Fraud Only (Class=1)", "Actual Legitimate Only (Class=0)"],
                horizontal=True,
            )
            if filter_choice == "Actual Fraud Only (Class=1)":
                filtered = sample_df[sample_df[TARGET_COLUMN] == 1]
            elif filter_choice == "Actual Legitimate Only (Class=0)":
                filtered = sample_df[sample_df[TARGET_COLUMN] == 0]
            else:
                filtered = sample_df

            if not filtered.empty:
                idx = st.selectbox(
                    "Select a real test transaction index",
                    options=list(filtered.index),
                    format_func=lambda i: (
                        f"Row #{i} | Amount=${filtered.loc[i, 'Amount']:.2f} | "
                        f"Actual={'FRAUD' if filtered.loc[i, TARGET_COLUMN] == 1 else 'Legit'}"
                    ),
                )
                row = filtered.loc[[idx], FEATURE_COLUMNS]
                actual = int(filtered.loc[idx, TARGET_COLUMN])
                prob = float(model.predict_proba(row)[0, 1])
                pred = int(prob >= threshold)

                r1, r2, r3 = st.columns(3)
                r1.metric("Predicted Fraud Probability", f"{prob:.2%}")
                r2.metric("Model Decision", "FRAUD ALERT" if pred == 1 else "Legitimate")
                r3.metric("Ground Truth Label", "Fraud (1)" if actual == 1 else "Legitimate (0)")

                with st.expander("View transaction feature vector"):
                    st.dataframe(row, use_container_width=True, hide_index=True)

        uploaded = st.file_uploader("Or upload a CSV with Time, V1..V28, Amount columns", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
            if missing:
                st.error(f"Uploaded CSV is missing required columns: {missing}")
            else:
                probs = model.predict_proba(batch_df[FEATURE_COLUMNS])[:, 1]
                scored = batch_df.copy()
                scored["fraud_probability"] = probs.round(4)
                scored["predicted_fraud"] = (probs >= threshold).astype(int)
                st.write(f"Flagged **{int(scored['predicted_fraud'].sum())}** of {len(scored)} transactions.")
                st.dataframe(scored.head(50), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
