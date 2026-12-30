import numpy as np
import pytest
import shap
from fastapi.testclient import TestClient

from dropout import api, config, data, explain, models, train

EXAMPLE = {k: f.examples[0] for k, f in api.Student.model_fields.items()}
client = TestClient(api.app)


@pytest.fixture(scope="module")
def df():
    return data.load()


def test_data_is_what_we_expect(df):
    assert df.shape == (4424, 37) and df.isna().sum().sum() == 0
    assert data.target(df).sum() == 1421


def test_early_stages_never_see_later_information(df):
    assert not [c for c in data.features(df, "enrolment") if "sem" in c]
    assert not [c for c in data.features(df, "after_sem1") if "2nd sem" in c or "sem 2" in c]


def test_left_out_columns_stay_out(df):
    banned = set(config.POSSIBLE_LEAKAGE + config.SENSITIVE + config.COHORT + [config.TARGET])
    for stage in config.STAGES:
        assert not banned & set(data.features(df, stage))


def test_missing_units_are_flagged_not_treated_as_failing(df):
    X = data.features(df, "after_sem1")
    assert X["No units recorded sem 1"].sum() == 180
    assert X["Pass rate sem 1"].between(0, 1).all()


def test_split_has_no_overlap_and_keeps_the_balance(df):
    a, b = data.split(df)
    assert not set(a.index) & set(b.index) and len(b) == 885
    assert abs(data.target(a).mean() - data.target(b).mean()) < 0.01


def test_threshold_picks_the_best_f1():
    assert 0.3 < train.best_threshold(np.array([0, 0, 0, 1, 1]), np.array([.1, .2, .3, .6, .9])) <= 0.6


def test_new_labels_do_not_break_the_model(df):
    X = data.features(df, "after_sem1").head(300)
    m = models.build("logistic_regression", list(X)).fit(X, data.target(df).head(300))
    odd = X.head(1).assign(**{"Application mode": 999})
    assert 0 <= m.predict_proba(odd)[0, 1] <= 1


def test_our_explanations_match_the_shap_library(df):
    saved = api.saved()
    X = data.features(data.split(df)[0], saved["stage"])
    prepare, lr = saved["model"].named_steps["prepare"], saved["model"].named_steps["model"]
    ready = prepare.transform(X)
    lib = shap.LinearExplainer(lr, shap.maskers.Independent(ready, len(ready))).shap_values(ready[:50])
    ours = explain.contributions(saved["model"], X.head(50), saved["average"])
    assert np.allclose(ours.sum(axis=1), lib.sum(axis=1), atol=1e-6)


def test_api_scores_a_struggling_student_higher():
    weak = client.post("/predict", json={**EXAMPLE, "units_approved": 0, "grade_average": 0}).json()
    strong = client.post("/predict", json={**EXAMPLE, "units_approved": 6, "grade_average": 15}).json()
    assert weak["dropout_risk"] > 0.7 > 0.3 > strong["dropout_risk"]
    assert weak["flagged"] and not strong["flagged"] and weak["reasons"][0]["factor"] == "Semester 1 results"


@pytest.mark.parametrize("bad", [{"course": 1}, {"units_approved": 9}, {"age_at_enrolment": 5}])
def test_api_rejects_impossible_records(bad):
    assert client.post("/predict", json={**EXAMPLE, **bad}).status_code == 422


def test_web_page_and_its_files_load():
    assert "Student Dropout Predictor" in client.get("/").text
    for name in ("style.css", "app.js", "atkinson-400.woff2"):
        assert client.get(f"/static/{name}").status_code == 200


def test_start_years_match_the_courses_history(df):
    from dropout import cohorts
    year = cohorts.start_year(df)
    assert sorted(year.unique()) == list(range(2008, 2018))
    assert (year[df.Course == 9003] >= 2011).all()    # Agronomy only appears from 2011
    assert (year[df.Course == 9500] <= 2016).all()    # Nursing takes 4 years, so 2017 has no outcomes yet


def test_cohort_model_only_learns_from_known_outcomes(df):
    from dropout import cohorts
    past = df[cohorts.known_by(df, 2015)]
    year = cohorts.start_year(past)
    assert year.max() == 2012 and year[past.Course == 9500].max() == 2011
