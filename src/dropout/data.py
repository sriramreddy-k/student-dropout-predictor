"""Load the UCI file, build features for each stage, and split it once."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

COURSES = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design", 8014: "Social Service (evening)",
    9003: "Agronomy", 9070: "Communication Design", 9085: "Veterinary Nursing", 9119: "Informatics Engineering",
    9130: "Equinculture", 9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management", 9773: "Journalism and Communication",
    9853: "Basic Education", 9991: "Management (evening)",
}


def load() -> pd.DataFrame:
    if not config.DATA_FILE.exists():
        raise SystemExit("data/raw/data.csv not found. See the Data section of the README.")
    df = pd.read_csv(config.DATA_FILE, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]   # one header has a stray tab
    return df


def target(df: pd.DataFrame) -> pd.Series:
    """1 = dropped out, 0 = graduated or still enrolled at the end of the normal course length."""
    return (df[config.TARGET] == "Dropout").astype(int)


def features(df: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Only the columns that would really be known at this stage, plus a pass rate per semester."""
    semesters = config.STAGES[stage]
    cols = config.CATEGORICAL + config.ENROLMENT + [c for n in semesters for c in config.semester_columns(n)]
    X = df[cols].copy()
    for n in semesters:
        credited, enrolled, _, approved, *_ = config.semester_columns(n)
        # Some students have 0 units recorded. That is missing data, not a 0% pass rate, so it gets its own flag.
        X[f"No units recorded sem {n}"] = (X[enrolled] == 0).astype(int)
        X[f"Pass rate sem {n}"] = (X[approved] / X[enrolled].where(X[enrolled] > 0)).fillna(0).clip(0, 1)
    return X


def split(df: pd.DataFrame):
    """One fixed split. The test rows are used once, at the very end."""
    return train_test_split(df, test_size=config.TEST_SIZE, random_state=config.SEED, stratify=df[config.TARGET])
