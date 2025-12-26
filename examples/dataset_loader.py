"""Utility functions for loading tabular datasets used in examples."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def _generate_complex_dataset(path: Path, rows: int = 600) -> None:
    """Generate a realistic binary classification dataset and persist it to ``path``."""
    rng = np.random.default_rng(42)

    age = rng.normal(loc=40, scale=10, size=rows)
    age = np.clip(age, 21, 64)

    years_experience = np.clip(age - rng.normal(23, 6, size=rows), 0, None)

    base_income = 32000 + years_experience * rng.normal(2500, 500, size=rows)
    nonlinear_component = (age ** 1.15) * 180
    income = base_income + nonlinear_component + rng.normal(0, 5000, size=rows)

    departments = np.array(["finance", "marketing", "engineering", "hr", "sales"])
    education_levels = np.array(["high_school", "bachelor", "master", "mba"])

    department = rng.choice(departments, size=rows, p=[0.2, 0.2, 0.25, 0.15, 0.2])
    education = rng.choice(education_levels, size=rows, p=[0.25, 0.35, 0.25, 0.15])

    dept_factor = np.select(
        [department == "engineering", department == "finance", department == "sales", department == "marketing"],
        [1.3, 1.1, 1.05, 0.95],
        default=0.85,
    )

    edu_factor = np.select(
        [education == "mba", education == "master", education == "bachelor"],
        [1.25, 1.15, 1.0],
        default=0.85,
    )

    logit = (
        0.025 * (income / 1000)
        + 0.55 * np.log1p(years_experience)
        + 0.018 * age
        + dept_factor * 0.8
        + edu_factor * 0.7
        - 5.0
    )
    probability = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, probability)

    performance_score = years_experience ** 0.5 * dept_factor + rng.normal(0, 0.4, size=rows)

    df = pd.DataFrame(
        {
            "age": age.round(1),
            "income": income.round(2),
            "years_experience": years_experience.round(1),
            "department": department,
            "education_level": education,
            "performance_score": performance_score.round(2),
            "target": target,
        }
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_dataset(path: str | Path, target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load a dataset from ``path`` and split it into features and target."""
    csv_path = Path(path)

    if not csv_path.exists() and csv_path.name == "complex_dataset.csv":
        _generate_complex_dataset(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    dataset = pd.read_csv(csv_path)
    if target_column not in dataset.columns:
        raise ValueError(f"Target column '{target_column}' missing from dataset at {csv_path}")

    X = dataset.drop(columns=[target_column])
    y = dataset[target_column]
    return X, y
