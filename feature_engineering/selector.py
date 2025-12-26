"""Feature selection helpers."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _ensure_series(feature_scores: Mapping | Sequence | pd.Series | np.ndarray) -> pd.Series:
	if isinstance(feature_scores, pd.Series):
		return feature_scores
	if isinstance(feature_scores, Mapping):
		return pd.Series(feature_scores)
	if isinstance(feature_scores, (list, tuple, np.ndarray)):
		return pd.Series(feature_scores)
	raise TypeError("feature_scores must be a Series, mapping, or one-dimensional sequence.")


def _ensure_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
	if isinstance(X, pd.DataFrame):
		return X
	if isinstance(X, np.ndarray):
		columns = [f"x{i}" for i in range(X.shape[1])]
		return pd.DataFrame(X, columns=columns)
	raise TypeError("X must be a pandas DataFrame or numpy ndarray.")


class TopKFeatureSelector(BaseEstimator, TransformerMixin):
	"""Select the top-k features based on a precomputed score vector."""

	def __init__(self, k: int) -> None:
		if k <= 0:
			raise ValueError("k must be positive.")
		self.k = k

	def fit(self, feature_scores: Mapping | Sequence | pd.Series | np.ndarray) -> "TopKFeatureSelector":
		scores = _ensure_series(feature_scores).dropna()
		if scores.empty:
			raise ValueError("feature_scores must contain at least one value.")

		scores = scores.sort_values(ascending=False)
		self.selected_features_ = list(scores.head(self.k).index)
		return self

	def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
		check_is_fitted(self, "selected_features_")
		X_df = _ensure_dataframe(X)

		missing = [feature for feature in self.selected_features_ if feature not in X_df.columns]
		if missing:
			raise ValueError(f"Selected features not present in input: {missing}")

		return X_df[self.selected_features_].copy()
