"""The baseline and three models. Each one is a full pipeline, so nothing is learned from held-out rows."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def _prepare(numeric: list[str]) -> ColumnTransformer:
    # Codes such as Course 9500 are labels, not amounts, so they are one-hot encoded.
    # Rare labels (under 20 students) are grouped together, and labels never seen before are ignored.
    labels = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    return ColumnTransformer([("label", labels, config.CATEGORICAL), ("number", StandardScaler(), numeric)])


def build(name: str, columns: list[str]) -> Pipeline:
    numeric = [c for c in columns if c not in config.CATEGORICAL]
    model = {
        "baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=5000, alpha=3.0),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=config.SEED),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0,
            random_state=config.SEED),
    }[name]
    return Pipeline([("prepare", _prepare(numeric)), ("model", model)])


# Simplest first: used to break near-ties
NAMES = ["baseline", "logistic_regression", "random_forest", "gradient_boosting"]
