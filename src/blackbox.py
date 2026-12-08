import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC
SEED = 42


def build_model(name, seed):
    num = "passthrough" if name == "random_forest" else StandardScaler()
    prep = ColumnTransformer([
        ("num", num, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])

    if name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed,
        )
    elif name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32), early_stopping=True,
            max_iter=300, random_state=seed,
        )
    elif name == "logreg":
        clf = LogisticRegression(max_iter=2000)
    else:
        raise ValueError(name)

    return Pipeline([("prep", prep), ("clf", clf)])


class BlackBox:
    def __init__(self, model: Pipeline, name: str):
        self.model = model
        self.name = name

    def proba(self, Z: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(Z[FEATURES])[:, 1]

    def predict(self, Z: pd.DataFrame) -> np.ndarray:
        return self.model.predict(Z[FEATURES])

    __call__ = predict


def train_blackbox(name, X_train, y_train, seed: int = SEED) -> BlackBox:
    model = build_model(name, seed)
    model.fit(X_train, y_train)
    return BlackBox(model, name)


def evaluate_model(bb: BlackBox, X, y) -> dict:
    p = bb.proba(X)
    pred = bb.predict(X)
    return {
        "model": bb.name,
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, p),
    }
