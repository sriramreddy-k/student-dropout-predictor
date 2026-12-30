"""Would it have worked on later year groups, and was there still time to help?

The dataset has no start year, but every row carries Portugal's GDP growth, unemployment and inflation for one year.
The 10 GDP values match PORDATA's figures for 2008 to 2017 exactly, so the start year can be worked out.

For each start year from 2012 to 2017 the model is trained only on students whose outcome would already have been
known at the end of semester 1: those who started at least 3 years earlier, or 4 for Nursing, a 4-year degree.

Run:  python -m dropout.cohorts
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config, data, models
from .train import DEPLOY_STAGE, best_threshold, measure

# GDP growth in Portugal, %. Source: PORDATA / INE, "Real GDP growth rate"
GDP_YEAR = {0.32: 2008, -3.12: 2009, 1.74: 2010, -1.70: 2011, -4.06: 2012,
            -0.92: 2013, 0.79: 2014, 1.79: 2015, 2.02: 2016, 3.51: 2017}
TEST_YEARS = range(2012, 2018)
NURSING = 9500
MODEL = "logistic_regression"   # the model already chosen in train.py; nothing is re-tuned here


def start_year(df: pd.DataFrame) -> pd.Series:
    year = df["GDP"].round(2).map(GDP_YEAR)
    if year.isna().any():
        raise ValueError("A GDP value doesn't match any known year.")
    return year.astype(int)


def known_by(df: pd.DataFrame, year: int) -> pd.Series:
    """Students whose final outcome was known when the `year` intake finished semester 1."""
    length = np.where(df["Course"] == NURSING, 4, 3)
    return start_year(df) + length <= year


def predict_year(df: pd.DataFrame, year: int, stage: str) -> pd.DataFrame:
    past, now = df[known_by(df, year)], df[start_year(df) == year]
    X, y = data.features(past, stage), data.target(past)
    folds = StratifiedKFold(config.FOLDS, shuffle=True, random_state=config.SEED)
    oof = cross_val_predict(models.build(MODEL, list(X)), X, y, cv=folds, method="predict_proba")[:, 1]
    cut = best_threshold(y, oof)
    prob = models.build(MODEL, list(X)).fit(X, y).predict_proba(data.features(now, stage))[:, 1]
    return pd.DataFrame({"year": year, "trained_on": len(past), "actual": data.target(now), "probability": prob,
                         "flagged": prob >= cut, "cut_off": cut}, index=now.index)


def still_there(df: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """The data has no leaving dates. The closest clue is whether a student sat anything in semester 2."""
    out = pred[pred.actual == 1]
    rows = df.loc[out.index]
    sat1 = rows[config.semester_columns(1)[2]] > 0
    sat2 = rows[config.semester_columns(2)[2]] > 0
    passed2 = rows[config.semester_columns(2)[3]] > 0
    # Students with no units recorded in a semester are missing data, so they can't be placed
    known = (rows[config.semester_columns(1)[1]] > 0) & (rows[config.semester_columns(2)[1]] > 0)
    caught = out.flagged & known
    return {"dropouts": len(out), "caught": int(out.flagged.sum()), "caught_with_records": int(caught.sum()),
            "caught_and_sat_semester_2": int((caught & sat2).sum()),
            "caught_and_passed_something_in_semester_2": int((caught & passed2).sum()),
            "caught_but_sat_nothing_in_semester_1": int((caught & ~sat1).sum())}


def main() -> None:
    df = data.load()
    report = {"stages": {}}
    for stage in ("enrolment", DEPLOY_STAGE):
        pred = pd.concat([predict_year(df, y, stage) for y in TEST_YEARS])
        flag = pred.flagged.to_numpy()
        # Each year has its own cut-off, so score the flags by passing them through as 0/1
        by_year = []
        for year, p in pred.groupby("year"):
            m = measure(p.actual.to_numpy(), p.probability.to_numpy(), p.cut_off.iloc[0])
            by_year.append({"start_year": int(year), "trained_on": int(p.trained_on.iloc[0]), "cut_off": float(p.cut_off.iloc[0]), **m})
        actual = pred.actual.to_numpy()
        total = measure(actual, flag.astype(float), 0.5)
        for k in ("roc_auc", "average_precision", "brier"):
            total.pop(k)
        total["roc_auc_average_over_years"] = float(np.mean([r["roc_auc"] for r in by_year]))
        report["stages"][stage] = {"all_years": total, "by_year": by_year, "time_left": still_there(df, pred)}
        print(f"\n{stage}")
        for r in by_year:
            print(f"  {r['start_year']}: trained on {r['trained_on']:4}, tested on {r['n']}, AUC {r['roc_auc']:.3f}, "
                  f"caught {r['caught']} of {r['dropouts']}, {r['false_alarms']} false alarms")
        print("  all years:", {k: round(v, 3) for k, v in total.items()})
        print("  time left:", report["stages"][stage]["time_left"])
    (config.REPORTS / "cohort_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
