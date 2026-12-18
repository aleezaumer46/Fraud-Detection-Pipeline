# Fraud Detection Pipeline (Supervised Learning)

A leak-free supervised machine learning pipeline built to detect fraudulent credit card transactions in a heavily imbalanced dataset (**284,807 transactions**, where only **492 cases / 0.17%** are fraud).

Instead of chasing misleading **Accuracy** (`99.83%` even if a model catches zero fraud), this project enforces a strict **Zero-Leakage Protocol** using `imblearn.pipeline.Pipeline`, **SMOTE** oversampling strictly inside cross-validation folds, 5-fold stratified `GridSearchCV`, and evaluation on **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **PR-AUC**.

## Visual Results

### Class Imbalance
![Extreme Class Imbalance](assets/class_imbalance.png)

### ROC & Precision-Recall Curves
![ROC and PR Curves](assets/roc_pr_curves.png)

### Untouched Test Set Confusion Matrices
![Confusion Matrices](assets/confusion_matrices.png)

## Evaluation Summary (Untouched 20% Stratified Test Set)

Tested on **56,962** held-out transactions (**56,864** legitimate, **98** fraudulent):

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Frauds Caught (TP / 98) | False Alarms (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline (*Accuracy Trap: 99.83% Acc*) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0017 | 0 | 0 |
| Logistic Regression + `StandardScaler` + SMOTE (`C=0.01, k=5`) | 0.0585 | **0.9184** | 0.1100 | 0.9715 | 0.7133 | **90** | 1,448 |
| **Random Forest + SMOTE (`max_depth=10, k=5`)** | **0.4223** | 0.8878 | **0.5724** | **0.9772** | **0.8247** | 87 | **119** |

Why the two pipelines differ:
- **Logistic Regression** is scale-sensitive, so `StandardScaler` lives inside `imblearn.pipeline.Pipeline` right before `SMOTE` to prevent test mean/variance leakage. It achieves higher recall (`91.84%`) at the cost of more false positives (`1,448`).
- **Random Forest** splits ordinally and is invariant to feature scaling, so it skips `StandardScaler` and reaches **0.9772 ROC-AUC** / **0.8247 PR-AUC** while cutting false alarms by more than **12x**.

## Project Structure

- `data/creditcard.csv.gz` — Compressed ULB credit card transactions dataset (`Time`, `V1`–`V28`, `Amount`, `Class`)
- `src/fraud_pipeline/data.py` — Schema validation, dataset loading, and stratified train/test splitting
- `src/fraud_pipeline/pipelines.py` — Leak-free `imblearn` pipelines (`StandardScaler + SMOTE + LogisticRegression`, `SMOTE + RandomForestClassifier`) and 5-fold `GridSearchCV`
- `src/fraud_pipeline/evaluation.py` — Accuracy-trap baseline, Precision/Recall/F1/ROC-AUC/PR-AUC computation, and plot generation
- `src/fraud_pipeline/trainer.py` — End-to-end training workflow and artifact export
- `train.py` — CLI runner for full training & tuning
- `app.py` — Local Streamlit dashboard for metric exploration and held-out transaction scoring
- `notebooks/Fraud_Detection_Pipeline.ipynb` — Step-by-step walkthrough notebook
- `tests/test_pipeline.py` — Automated `pytest` suite verifying schema, zero-leakage splitting, CV tuning, and Streamlit UI rendering

## Running Locally

```bash
pip install -r requirements.txt

# 1. Train & evaluate both SMOTE pipelines (saves models/ and assets/)
python train.py

# 2. Launch the local Streamlit dashboard
streamlit run app.py

# 3. Run the automated test suite
pytest -v
```
