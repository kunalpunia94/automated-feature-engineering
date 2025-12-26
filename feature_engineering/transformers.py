"""Custom transformers for feature engineering workflows.

Each transformer follows the scikit-learn estimator interface so that they
compose naturally inside pipelines.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PolynomialFeatures
from sklearn.utils.validation import check_is_fitted


def _ensure_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Return ``X`` as a DataFrame, creating default column names when needed."""

    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, np.ndarray):
        column_names = [f"x{i}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=column_names)
    raise TypeError("Input must be a pandas DataFrame or numpy ndarray.")


class PolynomialTransformer(BaseEstimator, TransformerMixin):
    """Generate polynomial and interaction terms using ``PolynomialFeatures``."""

    def __init__(
        self,
        degree: int = 2,
        *,
        include_bias: bool = False,
        interaction_only: bool = False,
    ) -> None:
        self.degree = degree
        self.include_bias = include_bias
        self.interaction_only = interaction_only

    def fit(self, X: pd.DataFrame | np.ndarray, y: Optional[pd.Series] = None) -> "PolynomialTransformer":
        X_df = _ensure_dataframe(X)
        self._poly = PolynomialFeatures(
            degree=self.degree,
            include_bias=self.include_bias,
            interaction_only=self.interaction_only,
        )
        self._poly.fit(X_df)
        self.feature_names_in_ = list(X_df.columns)
        self.feature_names_out_ = list(self._poly.get_feature_names_out(self.feature_names_in_))
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        check_is_fitted(self, "_poly")
        X_df = _ensure_dataframe(X)
        transformed = self._poly.transform(X_df)
        return pd.DataFrame(transformed, index=X_df.index, columns=self.feature_names_out_)


class BinningTransformer(BaseEstimator, TransformerMixin):
    """Discretise numeric features into ordinal bins using ``pandas.cut``."""

    def __init__(
        self,
        n_bins: int = 5,
        *,
        right: bool = True,
        columns: Optional[Sequence[str]] = None,
    ) -> None:
        self.n_bins = n_bins
        self.right = right
        self.columns = None if columns is None else list(columns)

    def fit(self, X: pd.DataFrame | np.ndarray, y: Optional[pd.Series] = None) -> "BinningTransformer":
        X_df = _ensure_dataframe(X)
        candidate_columns = self.columns or list(X_df.select_dtypes(include="number").columns)
        if not candidate_columns:
            raise ValueError("BinningTransformer requires at least one numeric column to bin.")

        self.bin_edges_: Dict[str, np.ndarray] = {}
        self.columns_ = candidate_columns

        for column in self.columns_:
            series = X_df[column].astype(float)
            _, bin_edges = pd.cut(
                series,
                bins=self.n_bins,
                retbins=True,
                right=self.right,
                duplicates="drop",
            )
            if len(bin_edges) <= 1:
                # Fall back to a single bin when the column is constant.
                bin_edges = np.array([series.min() - 0.5, series.max() + 0.5])
            self.bin_edges_[column] = bin_edges
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        check_is_fitted(self, "bin_edges_")
        X_df = _ensure_dataframe(X)
        transformed = X_df.copy()

        for column in self.columns_:
            if column not in transformed.columns:
                raise ValueError(f"Column '{column}' missing during transform.")
            bin_edges = self.bin_edges_[column]
            transformed[column] = pd.cut(
                transformed[column].astype(float),
                bins=bin_edges,
                labels=False,
                include_lowest=True,
                right=self.right,
            ).astype(float)

        return transformed


class TargetEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical features with smoothed target means."""

    def __init__(
        self,
        columns: Optional[Sequence[str]] = None,
        *,
        min_samples_leaf: int = 1,
        smoothing: float = 1.0,
        handle_unknown: str = "global",
        handle_missing: str = "global",
    ) -> None:
        self.columns = None if columns is None else list(columns)
        self.min_samples_leaf = min_samples_leaf
        self.smoothing = smoothing
        self.handle_unknown = handle_unknown
        self.handle_missing = handle_missing

    def fit(self, X: pd.DataFrame | np.ndarray, y: Sequence[int | float]) -> "TargetEncoder":
        if y is None:
            raise ValueError("Target vector 'y' is required for target encoding.")
        X_df = _ensure_dataframe(X)
        y_series = pd.Series(y).astype(float)
        if y_series.ndim != 1:
            raise ValueError("Target vector 'y' must be one-dimensional.")

        if self.smoothing <= 0:
            raise ValueError("'smoothing' must be positive.")

        if self.min_samples_leaf < 1:
            raise ValueError("'min_samples_leaf' must be at least 1.")

        if self.handle_unknown not in {"global", "ignore"}:
            raise ValueError("'handle_unknown' must be 'global' or 'ignore'.")

        if self.handle_missing not in {"global", "ignore"}:
            raise ValueError("'handle_missing' must be 'global' or 'ignore'.")

        if self.columns:
            target_columns = list(self.columns)
        else:
            target_columns = list(
                X_df.select_dtypes(include=["object", "category", "bool"]).columns
            )
            if not target_columns:
                raise ValueError("No categorical columns found to encode.")

        self.global_mean_ = y_series.mean()
        self.columns_ = target_columns
        self.category_mappings_: Dict[str, pd.Series] = {}

        for column in self.columns_:
            col_data = X_df[column].astype("category")
            stats = (
                pd.DataFrame({"target": y_series, column: col_data})
                .groupby(column, observed=True)["target"]
                .agg(["mean", "count"])
            )
            counts = stats["count"]
            means = stats["mean"]
            smoothing = 1 / (1 + np.exp(-(counts - self.min_samples_leaf) / self.smoothing))
            encodings = self.global_mean_ * (1 - smoothing) + means * smoothing
            self.category_mappings_[column] = encodings

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        check_is_fitted(self, ["category_mappings_", "columns_", "global_mean_"])
        X_df = _ensure_dataframe(X).copy()

        for column in self.columns_:
            if column not in X_df.columns:
                raise ValueError(f"Column '{column}' missing during transform.")

            mapping = self.category_mappings_[column]
            encoded = X_df[column].map(mapping)

            if self.handle_missing == "global":
                encoded = encoded.fillna(self.global_mean_)
            if self.handle_unknown == "global":
                encoded = encoded.fillna(self.global_mean_)

            X_df[column] = encoded.astype(float)

        return X_df
