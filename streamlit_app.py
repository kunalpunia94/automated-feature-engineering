"""Streamlit UI for the Automated Feature Engineering engine."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import sys

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

# Ensure project modules are importable when running via Streamlit
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.dataset_loader import load_dataset
from examples.run_pipeline import (
    PipelineResult,
    SUPERVISED_MODELS,
    UNSUPERVISED_MODELS,
    run_supervised_feature_engineering,
    run_unsupervised_feature_engineering,
)

DATA_DIR = PROJECT_ROOT / "data"
DATASET_OPTIONS = [
    "Breast Cancer (Sklearn)",
    "Complex Synthetic Dataset",
    "Sample Dataset",
    "Upload Custom CSV",
]

LEARNING_TYPE_OPTIONS = {
    "Supervised Learning (With Target)": "supervised",
    "Unsupervised Learning (Without Target)": "unsupervised",
}


def _load_predefined_dataset(option: str, mode: str) -> Tuple[str, pd.DataFrame, Optional[pd.Series]]:
    if option == "Breast Cancer (Sklearn)":
        dataset = load_breast_cancer(as_frame=True)
        X = dataset.data
        y = pd.Series(dataset.target, name="target")
        return "Breast Cancer (Sklearn)", X, y if mode == "supervised" else None

    if option == "Complex Synthetic Dataset":
        csv_path = DATA_DIR / "complex_dataset.csv"
        X, y = load_dataset(csv_path, target_column="target")
        return "Complex Synthetic Dataset", X, y if mode == "supervised" else None

    if option == "Sample Dataset":
        csv_path = DATA_DIR / "sample.csv"
        X, y = load_dataset(csv_path, target_column="target")
        return "Sample Dataset", X, y if mode == "supervised" else None

    raise ValueError("Unsupported dataset option")


def _guess_target_column(dataframe: pd.DataFrame) -> Tuple[Optional[str], bool]:
    lowercase_map = {column.lower(): column for column in dataframe.columns}
    preferred = ["target", "label", "class", "outcome", "y"]
    for candidate in preferred:
        if candidate in lowercase_map:
            return lowercase_map[candidate], True

    if dataframe.shape[1] >= 2:
        return dataframe.columns[-1], False
    return None, False


def _prepare_custom_dataset(
    uploaded_file: Optional[bytes],
    mode: str,
) -> Tuple[Optional[str], Optional[pd.DataFrame], Optional[pd.Series]]:
    if uploaded_file is None:
        st.info("Upload a CSV file to continue.")
        return None, None, None

    try:
        dataframe = pd.read_csv(uploaded_file)
    except Exception as exc:  # pragma: no cover - Streamlit handles UI
        st.error(f"Failed to read CSV file: {exc}")
        return None, None, None

    if dataframe.empty:
        st.warning("Uploaded dataset is empty.")
        return None, None, None

    if mode == "unsupervised":
        st.info("Using all columns as features for unsupervised analysis.")
        return "Custom Upload", dataframe, None

    if dataframe.shape[1] < 2:
        st.warning("Dataset must include at least one feature column and one target column.")
        return None, None, None

    inferred_target, confident = _guess_target_column(dataframe)

    if inferred_target is None:
        target_column = st.selectbox("Select target column", options=list(dataframe.columns))
    elif confident:
        st.info(f"Detected target column: **{inferred_target}**")
        target_column = inferred_target
    else:
        default_index = list(dataframe.columns).index(inferred_target)
        target_column = st.selectbox(
            "Select target column",
            options=list(dataframe.columns),
            index=default_index,
            help="Change this if you prefer a different target column.",
        )

    X = dataframe.drop(columns=[target_column])
    y = dataframe[target_column]
    return "Custom Upload", X, pd.Series(y, name=target_column)


def _ensure_numeric_target(y: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(y):
        return y
    encoded = pd.Series(pd.Categorical(y).codes, index=y.index, name=y.name)
    if encoded.nunique() <= 1:
        raise ValueError("Target column must contain at least two unique classes.")
    return encoded


def _render_learning_explanation(mode: str) -> None:
    if mode == "supervised":
        st.info(
            """
            **Supervised learning** pairs engineered features with a labelled target. Accuracy is reported
            because predictions can be checked against known outcomes.
            """
        )
    else:
        st.info(
            """
            **Unsupervised learning** analyses patterns without labels. The pipeline highlights structure by
            clustering or reducing dimensions, so accuracy is not calculated.
            """
        )


def _display_results(result: PipelineResult) -> None:
    st.success("Pipeline executed successfully.")
    col1, col2, col3 = st.columns(3)
    col1.metric("Raw features", f"{result.raw_feature_count}")
    col2.metric("Engineered features", f"{result.engineered_feature_count}")

    if result.mode == "supervised":
        accuracy = result.details.get("accuracy", float("nan"))
        col3.metric("Accuracy", f"{accuracy:.3f}")
    else:
        details = result.details
        if "clusters" in details and "noise_points" in details:
            col3.metric("Clusters", f"{details['clusters']}")
            st.caption(f"Noise points detected: {details['noise_points']}")
        elif "clusters" in details:
            col3.metric("Clusters", f"{details['clusters']}")
        elif "explained_variance_ratio" in details:
            ratios = ", ".join(f"{value:.3f}" for value in details["explained_variance_ratio"])
            col3.metric("Components", f"{len(details['explained_variance_ratio'])}")
            st.caption(f"Explained variance ratios: {ratios}")


def main() -> None:
    st.set_page_config(page_title="Automated Feature Engineering Engine", layout="wide")

    st.sidebar.title("About")
    st.sidebar.markdown(
        """
        **Feature engineering** enriches raw data with informative signals that improve model performance.

        Supervised mode encodes categoricals, engineers interactions, scores features with the target, and trains
        the selected classifier. Unsupervised mode focuses on the feature space alone, removing noisy signals before
        clustering or reducing dimensionality.
        """
    )

    st.title("Automated Feature Engineering Engine")
    learning_label = st.radio("Learning Type", list(LEARNING_TYPE_OPTIONS.keys()))
    mode = LEARNING_TYPE_OPTIONS[learning_label]
    _render_learning_explanation(mode)

    dataset_choice = st.radio("Choose a dataset", DATASET_OPTIONS, index=0)

    dataset_name: Optional[str] = None
    features: Optional[pd.DataFrame] = None
    target: Optional[pd.Series] = None

    if dataset_choice == "Upload Custom CSV":
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        dataset_name, features, target = _prepare_custom_dataset(uploaded_file, mode)
    else:
        try:
            dataset_name, features, target_series = _load_predefined_dataset(dataset_choice, mode)
            target = target_series
        except FileNotFoundError as exc:
            st.error(f"Dataset missing: {exc}")
        except ValueError as exc:
            st.error(str(exc))

    model_options = list(SUPERVISED_MODELS.keys()) if mode == "supervised" else list(UNSUPERVISED_MODELS.keys())
    model_choice = st.selectbox("Select model", options=model_options)

    run_pipeline = st.button("Run Feature Engineering Pipeline", use_container_width=True)

    if run_pipeline:
        if features is None:
            st.warning("Provide a dataset before running the pipeline.")
            return

        try:
            if mode == "supervised":
                if target is None:
                    st.warning("Select a valid target column for supervised learning.")
                    return
                numeric_target = _ensure_numeric_target(target)
                result = run_supervised_feature_engineering(features, numeric_target, model_choice)
            else:
                result = run_unsupervised_feature_engineering(features, model_choice)
        except ValueError as exc:
            st.warning(f"Pipeline could not complete: {exc}")
            return
        except Exception as exc:  # pragma: no cover - protects Streamlit runtime
            st.error(f"Unexpected error during pipeline execution: {exc}")
            return

        st.markdown(f"### Results for **{dataset_name}**")
        st.caption(f"Mode: {mode.capitalize()} | Model: {model_choice}")
        _display_results(result)


if __name__ == "__main__":
    main()