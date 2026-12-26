"""Web API: send one student's record after semester 1, get a risk score and the main reasons.

Run:   uvicorn dropout.api:app --reload
Then:  http://127.0.0.1:8000 (web page) or /docs (API test page)
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from . import config, data, explain

app = FastAPI(title="Student Dropout Predictor", version="1.0.0",
              description="Estimates dropout risk at the end of semester 1. A learning project: not for decisions about real students.")
WEB = Path(__file__).parent / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


class Student(BaseModel):
    course: int = Field(description="Course code, see GET /courses", examples=[9254])
    application_mode: int = Field(description="Application route code from the UCI page", examples=[17])
    application_order: int = Field(ge=0, le=9, examples=[1])
    daytime: bool = Field(description="True for daytime classes, false for evening", examples=[True])
    previous_qualification: int = Field(description="Qualification code from the UCI page", examples=[1])
    previous_qualification_grade: float = Field(ge=0, le=200, examples=[130])
    admission_grade: float = Field(ge=0, le=200, examples=[125])
    displaced: bool = Field(examples=[True])
    scholarship: bool = Field(examples=[False])
    age_at_enrolment: int = Field(ge=16, le=100, examples=[19])
    units_credited: int = Field(ge=0, le=30, examples=[0])
    units_enrolled: int = Field(ge=0, le=30, examples=[6])
    evaluations: int = Field(ge=0, le=60, examples=[8])
    units_approved: int = Field(ge=0, le=30, examples=[3])
    grade_average: float = Field(ge=0, le=20, examples=[11.5])
    units_without_evaluation: int = Field(ge=0, le=30, examples=[0])

    @model_validator(mode="after")
    def check(self):
        if self.course not in data.COURSES:
            raise ValueError("Unknown course code. See GET /courses.")
        if self.units_approved > self.units_enrolled:
            raise ValueError("units_approved can't be more than units_enrolled.")
        return self


class Reason(BaseModel):
    factor: str
    effect: str


class Prediction(BaseModel):
    dropout_risk: float
    flagged: bool
    cut_off: float
    reasons: list[Reason]


def to_frame(s: Student) -> pd.DataFrame:
    sem = config.semester_columns(1)
    row = {
        "Course": s.course, "Application mode": s.application_mode, "Previous qualification": s.previous_qualification,
        "Application order": s.application_order, "Daytime/evening attendance": int(s.daytime),
        "Previous qualification (grade)": s.previous_qualification_grade, "Admission grade": s.admission_grade,
        "Displaced": int(s.displaced), "Scholarship holder": int(s.scholarship), "Age at enrollment": s.age_at_enrolment,
        **dict(zip(sem, [s.units_credited, s.units_enrolled, s.evaluations, s.units_approved, s.grade_average,
                         s.units_without_evaluation])),
    }
    return data.features(pd.DataFrame([row]), "after_sem1")   # the same function used in training


@lru_cache
def saved() -> dict:
    if not config.MODEL_FILE.exists():
        raise HTTPException(status_code=503, detail="No model yet. Run: python -m dropout.train")
    return joblib.load(config.MODEL_FILE)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/courses")
def courses() -> dict[int, str]:
    return data.COURSES


@app.post("/predict", response_model=Prediction)
def predict(student: Student) -> Prediction:
    m = saved()
    X = to_frame(student)[m["columns"]]
    risk = float(m["model"].predict_proba(X)[0, 1])
    moved = explain.contributions(m["model"], X, m["average"]).iloc[0]
    top = moved[np.abs(moved) >= 0.1].sort_values(key=np.abs, ascending=False).head(3)
    return Prediction(dropout_risk=round(risk, 3), flagged=risk >= m["threshold"], cut_off=m["threshold"],
                      reasons=[Reason(factor=k, effect="raises risk" if v > 0 else "lowers risk") for k, v in top.items()])
