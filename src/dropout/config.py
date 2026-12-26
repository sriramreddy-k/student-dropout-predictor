"""Settings and column choices in one place, with the reason for each choice."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "raw" / "data.csv"
MODEL_FILE = ROOT / "models" / "dropout_model.joblib"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42
TEST_SIZE = 0.2   # same 80/20 split UCI recommends
FOLDS = 5

TARGET = "Target"

# --- What is known when a student enrols ---
CATEGORICAL = ["Course", "Application mode", "Previous qualification"]
ENROLMENT = [
    "Application order", "Daytime/evening attendance", "Previous qualification (grade)",
    "Admission grade", "Displaced", "Scholarship holder", "Age at enrollment",
]

# --- Added at the end of each semester ---
def semester_columns(n: int) -> list[str]:
    name = {1: "1st", 2: "2nd"}[n]
    kinds = ["credited", "enrolled", "evaluations", "approved", "grade", "without evaluations"]
    return [f"Curricular units {name} sem ({k})" for k in kinds]

# Three moments when a university could run the model
STAGES = {
    "enrolment": [],
    "after_sem1": [1],
    "after_sem2": [1, 2],
}

# --- Left out on purpose ---
# The dataset doesn't say WHEN these were recorded. Students who leave stop paying, so they may
# describe the result of dropping out instead of a warning sign.
POSSIBLE_LEAKAGE = ["Tuition fees up to date", "Debtor"]

# Personal characteristics that shouldn't decide who gets flagged.
SENSITIVE = ["Gender", "Nacionality", "International", "Educational special needs", "Marital status",
             "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]

# Only 10 different combinations in the whole file: they identify the intake year, not the student.
COHORT = ["Unemployment rate", "Inflation rate", "GDP"]
