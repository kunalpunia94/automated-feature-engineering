"""Generate a synthetic complex dataset for feature engineering demos."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    rows = 600

    age = rng.normal(loc=40, scale=10, size=rows)
    age = np.clip(age, 21, 64)

    years_experience = np.clip(age - rng.normal(23, 6, size=rows), 0, None)

    base_income = 32000 + years_experience * rng.normal(2500, 500, size=rows)
    nonlinear_component = (age ** 1.15) * 180
    income = base_income + nonlinear_component + rng.normal(0, 5000, size=rows)

    departments = np.array(["finance", "marketing", "engineering", "hr", "sales"])
    education_levels = np.array(["high_school", "bachelor", "master", "mba"])  # 4 categories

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

    output_path = Path(__file__).resolve().parents[1] / "data" / "complex_dataset.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {output_path}")


if __name__ == "__main__":
    main()
