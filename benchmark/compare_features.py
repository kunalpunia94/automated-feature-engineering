"""Benchmark raw versus engineered features on a tabular dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from feature_engineering.scoring import score_features
from feature_engineering.selector import TopKFeatureSelector
from feature_engineering.transformers import PolynomialTransformer


def _train_logistic_regression(X: pd.DataFrame, y) -> float:
	X_train, X_test, y_train, y_test = train_test_split(
		X,
		y,
		test_size=0.2,
		random_state=42,
		stratify=y,
	)
	model = LogisticRegression(max_iter=1000)
	model.fit(X_train, y_train)
	predictions = model.predict(X_test)
	return accuracy_score(y_test, predictions)


def main() -> None:
	"""Train baseline and engineered models and print their accuracies."""

	dataset = load_breast_cancer(as_frame=True)
	X_raw: pd.DataFrame = dataset.data
	y = dataset.target

	raw_accuracy = _train_logistic_regression(X_raw, y)

	poly = PolynomialTransformer(degree=2, include_bias=False)
	X_poly = poly.fit_transform(X_raw)

	feature_scores = score_features(X_poly, y, method="mutual_info")
	selector = TopKFeatureSelector(k=30)
	selector.fit(feature_scores)
	X_selected = selector.transform(X_poly)

	engineered_accuracy = _train_logistic_regression(X_selected, y)

	print(f"Raw feature accuracy: {raw_accuracy:.3f}")
	print(f"Engineered feature accuracy: {engineered_accuracy:.3f}")


if __name__ == "__main__":
	main()
