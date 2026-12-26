"""Why did a student get this score? Works out how much each part of their record moved it.

For logistic regression a SHAP value is simply: coefficient x (this student's value - the average value).
Several columns say nearly the same thing (units passed, pass rate, grade), and the model splits the credit
between them in ways that can look odd one by one. So we add them up into groups that make sense to a person.
"""
import numpy as np
import pandas as pd

from . import config


def group_of(column: str) -> str:
    if "sem 1" in column or "1st sem" in column:
        return "Semester 1 results"
    if "sem 2" in column or "2nd sem" in column:
        return "Semester 2 results"
    return {
        "Course": "Course", "Age at enrollment": "Age when they enrolled", "Scholarship holder": "Scholarship",
        "Application mode": "How they applied", "Application order": "How they applied",
        "Previous qualification": "Previous education", "Previous qualification (grade)": "Previous education",
        "Admission grade": "Previous education", "Displaced": "Living away from home",
        "Daytime/evening attendance": "Day or evening classes",
    }[column]


def _source_column(name: str) -> str:
    """'label__Course_9500' -> 'Course', 'number__Displaced' -> 'Displaced'"""
    kind, rest = name.split("__", 1)
    return next(c for c in config.CATEGORICAL if rest.startswith(c + "_")) if kind == "label" else rest


def average_input(model, X: pd.DataFrame) -> np.ndarray:
    return model.named_steps["prepare"].transform(X).mean(axis=0)


def contributions(model, X: pd.DataFrame, average: np.ndarray) -> pd.DataFrame:
    """One row per student, one column per group, in log-odds. Above 0 pushes towards dropping out."""
    prepare, lr = model.named_steps["prepare"], model.named_steps["model"]
    values = (prepare.transform(X) - average) * lr.coef_[0]
    groups = [group_of(_source_column(n)) for n in prepare.get_feature_names_out()]
    return pd.DataFrame(values, index=X.index).T.groupby(groups).sum().T
