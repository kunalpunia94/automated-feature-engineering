Live demo: https://automatedfeatureengineering.streamlit.app/

# automated-feature-engineering

## Overview
Automated Feature Engineering provides a concise toolkit for generating, scoring, and selecting informative features for tabular machine learning problems. The project demonstrates how to enrich raw data using polynomial expansions, intelligent binning, and target-based encodings while maintaining production-ready interfaces compatible with scikit-learn.

## Features
- Polynomial, binning, and target encoding transformers built on scikit-learn conventions.
- Scoring utilities that support mutual information and correlation.
- Top-k selector for ranking feature importance vectors.
- Supervised pipeline options for logistic regression, random forest, and SVM classifiers.
- Unsupervised workflows featuring KMeans, DBSCAN, and PCA-based dimensionality reduction.
- Benchmark script comparing baseline versus engineered performance.

## Learning Modes
- **Supervised:** Requires a labelled target column. Features are engineered, scored against the target, top signals are selected, and the chosen classifier reports accuracy.
- **Unsupervised:** Works without labels. Features are engineered, low-variance and highly correlated columns are removed, and the selected clustering or PCA model reports mode-specific statistics.

## Installation
1. Create and activate a Python 3.9+ virtual environment.
2. Install dependencies:
	```bash
	pip install -r requirements.txt
	```

## Usage
1. Run the example pipeline to produce polynomial features and train a model:
	```bash
	python examples/run_pipeline.py
	```
2. Compare raw and engineered feature performance:
	```bash
	python benchmark/compare_features.py
	```

## Streamlit App
1. Launch the interactive demo locally:
	```bash
	streamlit run streamlit_app.py
	```
	The app lets you switch between supervised and unsupervised modes, pick from the supported models, and evaluate built-in datasets or your own CSV uploads.
2. Deploy on Streamlit Cloud:
	- Push this repository to GitHub.
	- Create a new Streamlit Cloud app, pointing to `streamlit_app.py`.
	- Streamlit Cloud reads `requirements.txt` automatically; no extra configuration is required.
	- Redeploy after pushing code changes to keep the app up to date.

## Tech Stack
- Python 3.9+
- pandas, numpy
- scikit-learn
- featuretools
- streamlit
