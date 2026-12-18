"""Dataset loading, schema validation, and stratified splitting."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS: list[str] = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
TARGET_COLUMN: str = "Class"
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def resolve_dataset_path(project_root: Path | None = None) -> Path:
    """Locate the real credit card transactions dataset inside the project data folder."""
    root = project_root or PROJECT_ROOT
    candidates = [
        root / "data" / "creditcard.csv.gz",
        root / "data" / "creditcard.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Credit card fraud dataset not found. Expected 'data/creditcard.csv.gz' "
        "or 'data/creditcard.csv'."
    )


def load_transactions(dataset_path: Path | None = None) -> pd.DataFrame:
    """Load and validate the credit card transactions DataFrame."""
    path = dataset_path or resolve_dataset_path()
    df = pd.read_csv(path)

    expected = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[expected].copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype("int64")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values after type conversion.")

    invalid_labels = set(df[TARGET_COLUMN].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Target column 'Class' must contain only 0/1, found {invalid_labels}.")

    return df


def split_transactions(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split prior to any scaling or resampling."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def summarize_class_balance(y: pd.Series) -> dict[str, float | int]:
    """Return class counts and percentages for binary fraud labels."""
    total = int(len(y))
    fraud_count = int((y == 1).sum())
    legit_count = int((y == 0).sum())
    fraud_pct = (fraud_count / total * 100.0) if total else 0.0
    legit_pct = (legit_count / total * 100.0) if total else 0.0
    return {
        "total": total,
        "legitimate_count": legit_count,
        "fraud_count": fraud_count,
        "legitimate_pct": round(legit_pct, 4),
        "fraud_pct": round(fraud_pct, 4),
    }
