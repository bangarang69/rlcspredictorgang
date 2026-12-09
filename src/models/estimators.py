"""Model classes shared by training, evaluation and prediction (kept in their own module so
saved .pkl files load from any script). Each predicts P(team A wins a game)."""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.build_features import FEATURES

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ---------------- models: each has fit(df) and predict(df) -> P(A wins game) ----------------
class EloModel:
    def fit(self, df):
        return self

    def predict(self, df):
        return df["elo_p"].to_numpy()


class EloPlatt:
    def fit(self, df):
        self.m = LogisticRegression().fit(logit(df[["elo_p"]].to_numpy()), df["a_won"])
        return self

    def predict(self, df):
        return self.m.predict_proba(logit(df[["elo_p"]].to_numpy()))[:, 1]


class Logistic:
    def __init__(self, C):
        self.C = C

    def fit(self, df):
        self.m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                               LogisticRegression(C=self.C, max_iter=2000))
        self.m.fit(df[FEATURES], df["a_won"])
        return self

    def predict(self, df):
        return self.m.predict_proba(df[FEATURES])[:, 1]


class LightGBM:
    def __init__(self, params):
        self.params = params

    def fit(self, df):
        self.m = LGBMClassifier(**self.params).fit(df[FEATURES], df["a_won"])
        return self

    def predict(self, df):
        return self.m.predict_proba(df[FEATURES])[:, 1]


class Calibrator:
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p, y)
        else:
            self.m = LogisticRegression().fit(logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        if self.method == "isotonic":
            return self.m.predict(p)
        return self.m.predict_proba(logit(p).reshape(-1, 1))[:, 1]
