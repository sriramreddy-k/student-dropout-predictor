# Student Dropout Predictor

Estimates which students are likely to drop out, using what a university knows at the end of semester 1, while there is still time to help.

**Live demo:** https://student-dropout-849605359478.europe-west1.run.app (the first load can be slow while it starts)

Built with scikit-learn on a public dataset of 4,424 students, with SHAP explanations and a FastAPI endpoint.

## Results

On 885 students the model had never seen, 284 of whom dropped out:

| When it runs | ROC AUC (95% range) | F1 | Dropouts caught | False alarms |
|---|---:|---:|---:|---:|
| At enrolment | 0.747 (0.713 to 0.779) | 0.589 | 193 of 284 (68%) | 178 |
| **After semester 1** | **0.886 (0.859 to 0.908)** | **0.729** | **223 of 284 (79%)** | **105** |
| After semester 2 | 0.899 (0.873 to 0.922) | 0.751 | 228 of 284 (80%) | 95 |

For comparison, flagging every student gives an F1 of 0.486.

**I chose the semester 1 version.** Waiting another semester catches only five more students in this test, and by then many have already gone: 220 of the 221 students with no semester 2 assessments dropped out.

### Models compared

Average ROC AUC from 5-fold cross-validation repeated 3 times, on training data only:

| Model | Enrolment | After semester 1 | After semester 2 |
|---|---:|---:|---:|
| Baseline (same score for everyone) | 0.500 | 0.500 | 0.500 |
| **Logistic regression** | 0.755 | 0.875 | 0.906 |
| Random forest | 0.754 | 0.879 | 0.907 |
| Gradient boosting | 0.750 | 0.875 | 0.905 |

The three models are within 0.005 of each other at every stage, so I used logistic regression because it is the easiest to explain. The rule was: take the simplest model within 0.01 of the best.

## What the data shows

![Dropout rate by share of semester 1 units passed](reports/figures/dropout_by_pass_rate.png)

![What moves the model's score most](reports/figures/shap_importance.png)

The risk percentages are close to what really happened, so a 60% score means roughly 60%:

![Predicted risk against actual dropout rate](reports/figures/calibration.png)

There is also a [chart by course](reports/figures/dropout_by_course.png).

## Decisions worth knowing about

- **Fee columns are left out.** 87% of students behind on fees dropped out, but the dataset doesn't say when that was recorded. They may have stopped paying because they had already left. Adding the columns raises cross-validated AUC from 0.874 to 0.896, but I don't trust that gain.
- **Personal characteristics are left out.** Gender, nationality, marital status, special needs and parents' jobs and education are not used. Adding them would raise AUC by only 0.003.
- **Blank records are not failures.** 180 students, all on one course, have zero units recorded. They get their own flag so they aren't treated as having failed everything.
- **The cut-off (0.32) comes from training data.** It gives the best F1 on out-of-fold predictions. The test set was not used to pick the model or the cut-off.
- **Dropout against everyone else.** Students still enrolled at the end of the normal course length count as not dropped out.

## Limits

- **Some flagged students may already have left.** Leaving out the 64 test students with no semester 1 assessments, it catches 177 of 238 dropouts (74%) and AUC is 0.875.
- **It doesn't work equally well for everyone.** It catches 84% of men who drop out and 73% of women, even though gender isn't an input. For under-23s it catches 69%, and for older students 88%, with more false alarms (27% against 14%).
- **One institution in Portugal.** It would need retraining and checking anywhere else.
- **It finds patterns, not causes.** A scholarship going with lower risk doesn't prove that scholarships prevent dropout.
- This is a learning project. A real version should only be used to offer support, with a person making the decision.

## Run it (Windows, Python 3.12)

```powershell
git clone https://github.com/sriramreddy-k/student-dropout-predictor.git
cd student-dropout-predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
$env:PYTHONPATH="src"

python -m dropout.train             # compare models, test, save the model
python -m dropout.charts            # draw the charts
pytest                              # tests
uvicorn dropout.api:app --reload    # web page at http://127.0.0.1:8000, API at /docs
```

On macOS/Linux use `source .venv/bin/activate` and `export PYTHONPATH=src`.

Example answer from `POST /predict`:

```json
{
  "dropout_risk": 0.655,
  "flagged": true,
  "cut_off": 0.32,
  "reasons": [
    {"factor": "Semester 1 results", "effect": "raises risk"},
    {"factor": "Course", "effect": "raises risk"},
    {"factor": "Scholarship", "effect": "raises risk"}
  ]
}
```

## Deployment

The page and API run in a Docker container on Google Cloud Run, with at most one instance. `requirements-app.txt` leaves out the training and charting libraries to keep the image small.

```powershell
gcloud run deploy student-dropout --source . --region europe-west1 --memory 1Gi --max-instances 1 --allow-unauthenticated
```

## Files

| File | What it does |
|---|---|
| `src/dropout/config.py` | Column choices and the reasons for them |
| `src/dropout/data.py` | Loads the data, builds features, makes the split |
| `src/dropout/models.py` | The baseline and three models |
| `src/dropout/train.py` | Compares, chooses, tests and saves |
| `src/dropout/explain.py` | Reasons behind each score (checked against the SHAP library) |
| `src/dropout/charts.py` | Charts for this page |
| `src/dropout/api.py` | FastAPI service |
| `src/dropout/web/` | The web page |
| `reports/results.json` | Every number quoted here |

## Data

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89. Used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The file in `data/raw` is unchanged.
