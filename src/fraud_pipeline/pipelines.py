"""Leak-free imblearn pipelines and GridSearchCV hyperparameter tuning."""

from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler


def build_linear_pipeline(
    random_state: int = 42,
    k_neighbors: int = 5,
    c_value: float = 1.0,
) -> ImbPipeline:
    """Create the scaled SMOTE + Logistic Regression pipeline."""
    return ImbPipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)),
            (
                "classifier",
                LogisticRegression(C=c_value, max_iter=1000, random_state=random_state),
            ),
        ]
    )


def build_ensemble_pipeline(
    random_state: int = 42,
    k_neighbors: int = 5,
    n_estimators: int = 30,
    max_depth: int | None = 20,
    max_samples: float | None = 0.2,
) -> ImbPipeline:
    """Create the scale-free SMOTE + Random Forest pipeline."""
    return ImbPipeline(
        steps=[
            ("smote", SMOTE(k_neighbors=k_neighbors, random_state=random_state)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    max_samples=max_samples,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def get_model_specs(
    random_state: int = 42,
    rf_estimators: int = 30,
    rf_max_samples: float | None = 0.2,
) -> dict[str, tuple[ImbPipeline, dict[str, list[Any]], int]]:
    """Return model pipelines, GridSearchCV parameter grids, and outer n_jobs."""
    return {
        "logistic_regression": (
            build_linear_pipeline(random_state=random_state),
            {
                "smote__k_neighbors": [3, 5, 7],
                "classifier__C": [0.01, 0.1, 1.0],
            },
            4,
        ),
        "random_forest": (
            build_ensemble_pipeline(
                random_state=random_state,
                n_estimators=rf_estimators,
                max_samples=rf_max_samples,
            ),
            {
                "smote__k_neighbors": [3, 5, 7],
                "classifier__max_depth": [10, 20, None],
            },
            1,
        ),
    }


def tune_pipeline(
    pipeline: ImbPipeline,
    param_grid: dict[str, list[Any]],
    X_train: Any,
    y_train: Any,
    cv_splits: int = 5,
    scoring: str = "roc_auc",
    n_jobs: int = -1,
    random_state: int = 42,
) -> GridSearchCV:
    """Tune preprocessing and classifier hyperparameters strictly inside StratifiedKFold."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search
