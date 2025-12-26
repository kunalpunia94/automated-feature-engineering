"""Feature scoring utilities for ranking engineered features."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def _ensure_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, np.ndarray):
        columns = [f"x{i}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=columns)
    raise TypeError("X must be a pandas DataFrame or numpy ndarray.")


def score_features(
    X: pd.DataFrame | np.ndarray,
    y: Iterable,
    method: str = "mutual_info",
    task: str = "classification",
) -> pd.Series:
    """Score features using the specified method.

    Parameters
    ----------
    X:
        Feature matrix as a DataFrame or ndarray.
    y:
        Target vector.
    method:
        Scoring strategy: ``"mutual_info"`` or ``"correlation"``.

    Returns
    -------
    pandas.Series
        Feature scores indexed by column name.
    """

    X_df = _ensure_dataframe(X)
    y_series = pd.Series(y)
    if y_series.ndim != 1:
        raise ValueError("Target vector 'y' must be one-dimensional.")

    method = method.lower()
    task = task.lower()

    if task not in {"classification", "regression"}:
        raise ValueError("Task must be 'classification' or 'regression'.")

    if method == "mutual_info":
        discrete_features = [
            pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            for dtype in X_df.dtypes
        ]

        if task == "classification":
            scores = mutual_info_classif(
                X_df,
                y_series,
                discrete_features=discrete_features,
                random_state=42,
            )
        else:
            scores = mutual_info_regression(
                X_df,
                y_series,
                discrete_features=discrete_features,
                random_state=42,
            )

        return pd.Series(scores, index=X_df.columns, name="mutual_info")

    if method == "correlation":
        if not pd.api.types.is_numeric_dtype(y_series):
            raise ValueError("Correlation scoring requires a numeric target vector.")

        correlations = X_df.apply(
            lambda column: column.astype(float).corr(y_series.astype(float))
        ).fillna(0.0)
        return correlations.abs().rename("correlation")

    raise ValueError("Unsupported scoring method. Choose 'mutual_info' or 'correlation'.")
