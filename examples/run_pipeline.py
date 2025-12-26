"""Run supervised and unsupervised feature engineering pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Literal, Tuple
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.multiclass import type_of_target

# Ensure project root is importable when running as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.dataset_loader import load_dataset
from feature_engineering.scoring import score_features
from feature_engineering.selector import TopKFeatureSelector
from feature_engineering.transformers import BinningTransformer, PolynomialTransformer, TargetEncoder


SUPERVISED_MODELS: Dict[str, Any] = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, solver="liblinear"),
    "Random Forest Classifier": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "Support Vector Machine (SVM)": lambda: SVC(kernel="rbf", probability=False),
}

UNSUPERVISED_MODELS: Dict[str, Any] = {
    "KMeans Clustering": lambda: KMeans(n_clusters=3, random_state=42, n_init=10),
    "DBSCAN": lambda: DBSCAN(eps=0.5, min_samples=5),
    "PCA (Dimensionality Reduction)": lambda: PCA(n_components=None, svd_solver="auto"),
}


@dataclass
class PipelineResult:
    """Container for summary statistics produced by the pipeline."""

    raw_feature_count: int
    engineered_feature_count: int
    model_name: str
    mode: Literal["supervised", "unsupervised"]
    details: Dict[str, Any]


def _check_classification_target(y: pd.Series) -> None:
    target_kind = type_of_target(y)
    if target_kind not in {"binary", "multiclass"}:
        raise ValueError(
            "Supervised mode expects a classification target. Try unsupervised mode for regression labels."
        )
    if y.nunique() < 2:
        raise ValueError("Target column must contain at least two unique classes.")


def _augment_with_binning(X: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    if not numeric_columns:
        return X.copy()

    binner = BinningTransformer(columns=numeric_columns)
    binner.fit(X)
    binned_values = binner.transform(X)[numeric_columns].add_suffix("_binned")
    return pd.concat([X.reset_index(drop=True), binned_values.reset_index(drop=True)], axis=1)


def _prepare_supervised_features(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, int]:
    augmented = _augment_with_binning(X)
    categorical_columns = augmented.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    encoded = augmented.copy()

    if categorical_columns:
        encoder = TargetEncoder(columns=categorical_columns, min_samples_leaf=5, smoothing=5.0)
        encoder.fit(encoded, y)
        encoded = encoder.transform(encoded)

    poly = PolynomialTransformer(degree=2, include_bias=False)
    engineered = poly.fit_transform(encoded)

    feature_scores = score_features(engineered, y, method="mutual_info", task="classification")
    selector = TopKFeatureSelector(k=min(30, len(feature_scores)))
    selector.fit(feature_scores)
    selected = selector.transform(engineered)
    return selected, engineered.shape[1]


def _train_supervised_model(model_name: str, X: pd.DataFrame, y: Iterable) -> float:
    model_factory = SUPERVISED_MODELS.get(model_name)
    if model_factory is None:
        raise ValueError(f"Unsupported supervised model: {model_name}")

    model = model_factory()
    y_series = pd.Series(y)
    n_samples = len(y_series)
    unique_classes = y_series.nunique()

    base_test_size = 0.2
    min_test_samples = 2 if unique_classes > 1 else 1
    adjusted_test_size = max(base_test_size, min_test_samples / max(n_samples, 1))
    adjusted_test_size = min(adjusted_test_size, 0.4)

    stratify_labels = y_series if unique_classes > 1 else None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_series,
            test_size=adjusted_test_size,
            random_state=42,
            stratify=stratify_labels,
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_series,
            test_size=adjusted_test_size,
            random_state=42,
            stratify=None,
        )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return accuracy_score(y_test, predictions)


def run_supervised_feature_engineering(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
) -> PipelineResult:
    """Execute the supervised feature engineering pipeline and return accuracy."""

    _check_classification_target(y)
    raw_feature_count = X.shape[1]
    selected_X, engineered_feature_count = _prepare_supervised_features(X, y)
    accuracy = _train_supervised_model(model_name, selected_X, y)

    return PipelineResult(
        raw_feature_count=raw_feature_count,
        engineered_feature_count=engineered_feature_count,
        model_name=model_name,
        mode="supervised",
        details={"accuracy": accuracy},
    )


def _encode_categoricals_unsupervised(X: pd.DataFrame) -> pd.DataFrame:
    categoricals = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if not categoricals:
        return X.copy()
    encoded = pd.get_dummies(X, columns=categoricals, drop_first=False)
    return encoded


def _remove_low_variance_features(X: pd.DataFrame, threshold: float = 1e-4) -> pd.DataFrame:
    variances = X.var()
    keep_columns = variances[variances > threshold].index.tolist()
    if not keep_columns:
        return X
    return X[keep_columns]


def _remove_highly_correlated_features(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    if X.shape[1] <= 1:
        return X
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if (upper[column] > threshold).any()]
    remaining = X.drop(columns=to_drop) if to_drop else X
    return remaining if not remaining.empty else X


def _prepare_unsupervised_features(X: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    augmented = _augment_with_binning(X)
    encoded = _encode_categoricals_unsupervised(augmented)

    poly = PolynomialTransformer(degree=2, include_bias=False)
    engineered = poly.fit_transform(encoded)

    reduced = _remove_low_variance_features(engineered)
    reduced = _remove_highly_correlated_features(reduced)
    return reduced, engineered.shape[1]


def _summarise_unsupervised_output(model_name: str, model: Any, transformed: pd.DataFrame) -> Dict[str, Any]:
    if model_name == "KMeans Clustering":
        labels = model.fit_predict(transformed)
        unique_clusters = len({label for label in labels if label != -1})
        return {"clusters": int(unique_clusters)}

    if model_name == "DBSCAN":
        labels = model.fit_predict(transformed)
        unique_labels = set(labels)
        clusters = len([label for label in unique_labels if label != -1])
        noise = int((labels == -1).sum())
        return {"clusters": int(clusters), "noise_points": noise}

    if model_name == "PCA (Dimensionality Reduction)":
        model.fit(transformed)
        variance_ratio = model.explained_variance_ratio_
        top_components = variance_ratio[: min(3, len(variance_ratio))]
        rounded = [float(f"{value:.3f}") for value in top_components]
        return {"explained_variance_ratio": rounded}

    raise ValueError(f"Unsupported unsupervised model: {model_name}")


def run_unsupervised_feature_engineering(
    X: pd.DataFrame,
    model_name: str,
) -> PipelineResult:
    """Execute the unsupervised feature engineering pipeline and return model stats."""

    model_factory = UNSUPERVISED_MODELS.get(model_name)
    if model_factory is None:
        raise ValueError(f"Unsupported unsupervised model: {model_name}")

    raw_feature_count = X.shape[1]
    prepared_X, engineered_feature_count = _prepare_unsupervised_features(X)
    model = model_factory()
    details = _summarise_unsupervised_output(model_name, model, prepared_X)

    return PipelineResult(
        raw_feature_count=raw_feature_count,
        engineered_feature_count=engineered_feature_count,
        model_name=model_name,
        mode="unsupervised",
        details=details,
    )


def run_feature_engineering(X: pd.DataFrame, y: pd.Series) -> PipelineResult:
    """Backward-compatible entry point using logistic regression in supervised mode."""

    return run_supervised_feature_engineering(X, y, "Logistic Regression")


def _run_pipeline(dataset_name: str, X: pd.DataFrame, y: pd.Series) -> None:
    result = run_supervised_feature_engineering(X, y, "Logistic Regression")
    print("-----------------------------------")
    print(f"Dataset: {dataset_name}")
    print(f"Number of raw features: {result.raw_feature_count}")
    print(f"Number of engineered features: {result.engineered_feature_count}")
    accuracy = result.details.get("accuracy", float("nan"))
    print(f"Accuracy: {accuracy:.3f}")
    print("-----------------------------------")


def _data_folder_datasets(data_dir: Path) -> Iterator[Tuple[str, pd.DataFrame, pd.Series]]:
    """Yield datasets stored as CSV files within ``data_dir``."""

    for csv_path in sorted(data_dir.glob("*.csv")):
        try:
            X, y = load_dataset(csv_path, target_column="target")
        except (FileNotFoundError, ValueError) as error:
            print(f"Skipping {csv_path.name}: {error}")
            continue
        yield csv_path.stem, X, y


def main() -> None:
    breast_cancer = load_breast_cancer(as_frame=True)
    X_demo: pd.DataFrame = breast_cancer.data
    y_demo = breast_cancer.target

    _run_pipeline("breast_cancer", X_demo, y_demo)

    data_dir = Path(__file__).resolve().parents[1] / "data"
    complex_dataset_path = data_dir / "complex_dataset.csv"
    if not complex_dataset_path.exists():
        load_dataset(complex_dataset_path, target_column="target")

    for dataset_name, X_data, y_data in _data_folder_datasets(data_dir):
        _run_pipeline(dataset_name, X_data, y_data)


if __name__ == "__main__":
    main()
