"""Compare the models, pick one, test it once and save it.

Run:  python -m dropout.train
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate

from . import config, data, explain, models

DEPLOY_STAGE = "after_sem1"


def best_threshold(y, prob) -> float:
    """The cut-off with the best F1 for dropouts. Always called on out-of-fold training predictions, never on test."""
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    return float(grid[int(np.argmax([f1_score(y, prob >= t) for t in grid]))])


def compare(train: pd.DataFrame) -> pd.DataFrame:
    """Every model at every stage, on the same 5 folds repeated 3 times."""
    y, rows = data.target(train), []
    cv = RepeatedStratifiedKFold(n_splits=config.FOLDS, n_repeats=3, random_state=config.SEED)
    for stage in config.STAGES:
        X = data.features(train, stage)
        for name in models.NAMES:
            s = cross_validate(models.build(name, list(X)), X, y, cv=cv, scoring=["roc_auc", "average_precision"])
            auc = s["test_roc_auc"]
            rows.append({"stage": stage, "model": name, "roc_auc": auc.mean(), "roc_auc_sd": auc.std(ddof=1),
                         "average_precision": s["test_average_precision"].mean()})
            print(f"{stage:11} {name:20} AUC {auc.mean():.3f} (sd {auc.std(ddof=1):.3f})")
    return pd.DataFrame(rows)


def choose(results: pd.DataFrame, stage: str) -> str:
    """The simplest model within 0.01 AUC of the best. A smaller gap than that isn't worth a harder model to explain."""
    r = results[results.stage == stage].set_index("model").roc_auc
    return next(m for m in models.NAMES if r[m] >= r.max() - 0.01)


def measure(y, prob, threshold: float) -> dict:
    flag = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flag).ravel()
    return {"n": int(len(y)), "dropouts": int(np.sum(y)), "roc_auc": roc_auc_score(y, prob),
            "average_precision": average_precision_score(y, prob), "brier": brier_score_loss(y, prob),
            "f1": f1_score(y, flag), "precision": precision_score(y, flag), "recall": recall_score(y, flag),
            "accuracy": float(np.mean(flag == y)), "caught": int(tp), "missed": int(fn), "false_alarms": int(fp),
            "correctly_cleared": int(tn)}


def interval(y, prob, threshold: float, n: int = 2000) -> dict:
    """95% range from resampling the test students, to show how much the scores could move by luck."""
    rng, y, out = np.random.default_rng(config.SEED), np.asarray(y), {"roc_auc": [], "f1": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        out["roc_auc"].append(roc_auc_score(y[i], prob[i]))
        out["f1"].append(f1_score(y[i], prob[i] >= threshold))
    return {k: [float(v) for v in np.percentile(vals, [2.5, 97.5])] for k, vals in out.items()}


def fit_stage(train, test, stage: str, name: str, extra: list[str] = ()):
    X, Xt = data.features(train, stage), data.features(test, stage)
    for c in extra:
        X[c], Xt[c] = train[c], test[c]
    y = data.target(train)
    folds = StratifiedKFold(config.FOLDS, shuffle=True, random_state=config.SEED)
    oof = cross_val_predict(models.build(name, list(X)), X, y, cv=folds, method="predict_proba")[:, 1]
    model = models.build(name, list(X)).fit(X, y)
    return model, best_threshold(y, oof), model.predict_proba(Xt)[:, 1], roc_auc_score(y, oof)


def group_check(test, prob, threshold: float) -> list[dict]:
    """Does it work equally well for groups it was never shown? (Gender isn't a model input.)"""
    y, rows = data.target(test).to_numpy(), []
    groups = {"Women": test.Gender == 0, "Men": test.Gender == 1,
              "Under 23 at enrolment": test["Age at enrollment"] < 23, "23 or over at enrolment": test["Age at enrollment"] >= 23}
    for name, mask in groups.items():
        m = mask.to_numpy()
        flag = prob[m] >= threshold
        rows.append({"group": name, "n": int(m.sum()), "dropout_rate": float(y[m].mean()),
                     "recall": recall_score(y[m], flag), "precision": precision_score(y[m], flag),
                     "false_alarm_rate": float(flag[y[m] == 0].mean())})
    return rows


def main() -> None:
    config.REPORTS.mkdir(exist_ok=True)
    config.MODEL_FILE.parent.mkdir(exist_ok=True)
    df = data.load()
    train, test = data.split(df)
    y_test = data.target(test).to_numpy()
    print(f"Train {len(train)}, test {len(test)}, dropout rate {data.target(df).mean():.1%}\n")

    results = compare(train)
    results.round(4).to_csv(config.REPORTS / "model_comparison.csv", index=False)

    report = {"deploy_stage": DEPLOY_STAGE, "stages": {}}
    for stage in config.STAGES:
        name = choose(results, stage)
        model, cut, prob, _ = fit_stage(train, test, stage, name)
        report["stages"][stage] = {"model": name, "threshold": cut, "test": measure(y_test, prob, cut),
                                   "test_95_range": interval(y_test, prob, cut)}
        t = report["stages"][stage]["test"]
        print(f"\nTEST {stage}: {name}, cut-off {cut}: AUC {t['roc_auc']:.3f}, F1 {t['f1']:.3f}, "
              f"caught {t['caught']} of {t['dropouts']}, {t['false_alarms']} false alarms")
        if stage == DEPLOY_STAGE:
            # Students with no assessments at all may already have left, so check the rest separately
            active = (test[config.semester_columns(1)[2]] > 0).to_numpy()
            report["active_students_only"] = measure(y_test[active], prob[active], cut)
            report["groups"] = group_check(test, prob, cut)
            X = data.features(train, stage)
            joblib.dump({"model": model, "threshold": cut, "stage": stage, "name": name, "columns": list(X),
                         "average": explain.average_input(model, X)}, config.MODEL_FILE)
            pd.DataFrame({"actual": y_test, "probability": prob}).to_csv(config.REPORTS / "test_predictions.csv", index=False)

    # What the left-out columns would have added (training data only, so the test set stays clean)
    name = report["stages"][DEPLOY_STAGE]["model"]
    base = fit_stage(train, test, DEPLOY_STAGE, name)[3]
    report["left_out_columns_cv_auc"] = {
        "as_built": base,
        "plus_fee_columns": fit_stage(train, test, DEPLOY_STAGE, name, config.POSSIBLE_LEAKAGE)[3],
        "plus_sensitive_columns": fit_stage(train, test, DEPLOY_STAGE, name, config.SENSITIVE)[3],
    }
    (config.REPORTS / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved the model and reports/results.json")


if __name__ == "__main__":
    main()
