"""Walk-forward model fitting: expanding window, refitted every quarter, with an embargo."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def refit_starts(first_test: str, last_date: pd.Timestamp, months: int = 3) -> list[pd.Timestamp]:
    starts = pd.date_range(first_test, last_date, freq=f"{months}MS")
    return list(starts)


def walk_forward(dates: pd.Series, X: pd.DataFrame, y: pd.Series, make_model, first_test: str = "2024-01-01",
                 months: int = 3, embargo_days: int = 2, kind: str = "proba") -> tuple[np.ndarray, list[dict]]:
    """Out-of-sample predictions for every row on or after ``first_test``.

    For the block starting at s, the model is fitted on rows with settlement date
    before s - embargo_days (and a known target), then predicts every row in
    [s, next start). Returns predictions and a log of the training windows.
    """
    dates = pd.to_datetime(dates).reset_index(drop=True)
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float))
    pred = np.full(len(X), np.nan)
    starts = refit_starts(first_test, dates.max(), months)
    log = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else dates.max() + pd.Timedelta(days=1)
        train = (dates < s - pd.Timedelta(days=embargo_days)) & y.notna()
        test = (dates >= s) & (dates < e)
        if not test.any():
            continue
        model = make_model()
        model.fit(X[train], y[train])
        if kind == "proba":
            pred[test.to_numpy()] = model.predict_proba(X[test])[:, 1]
        else:
            pred[test.to_numpy()] = model.predict(X[test])
        log.append({"test_start": s, "test_end": e, "train_last": dates[train].max(), "n_train": int(train.sum())})
    return pred, log


class SlotMean(BaseEstimator):
    """Climatology: the training mean (or median) of the target in each local half-hour slot."""

    def __init__(self, stat: str = "mean", proba: bool = False):
        self.stat = stat
        self.proba = proba

    def fit(self, X, y):
        s = pd.Series(np.asarray(y, dtype=float)).groupby(np.asarray(X["slot"]).astype(int))
        self.table_ = s.median() if self.stat == "median" else s.mean()
        self.default_ = float(np.median(y) if self.stat == "median" else np.mean(y))
        return self

    def predict(self, X):
        return pd.Series(np.asarray(X["slot"]).astype(int)).map(self.table_).fillna(self.default_).to_numpy()

    def predict_proba(self, X):
        p = np.clip(self.predict(X), 1e-6, 1 - 1e-6)
        return np.column_stack([1 - p, p])


class Columns(BaseEstimator):
    """Fit a model on a subset of columns."""

    def __init__(self, cols, model):
        self.cols = cols
        self.model = model

    def fit(self, X, y):
        self.model.fit(X[self.cols], y)
        return self

    def predict(self, X):
        return self.model.predict(X[self.cols])

    def predict_proba(self, X):
        return self.model.predict_proba(X[self.cols])


class PerSlot(BaseEstimator, RegressorMixin):
    """One model per local half-hour slot (the LEAR layout: a separate model per delivery period)."""

    def __init__(self, make):
        self.make = make

    def fit(self, X, y):
        slot = np.asarray(X["slot"]).astype(int)
        y = np.asarray(y, dtype=float)
        self.models_ = {}
        for s in np.unique(slot):
            m = self.make()
            m.fit(X[slot == s].drop(columns="slot"), y[slot == s])
            self.models_[s] = m
        return self

    def predict(self, X):
        slot = np.asarray(X["slot"]).astype(int)
        out = np.full(len(X), np.nan)
        for s in np.unique(slot):
            m = self.models_.get(s)
            if m is None:  # slot unseen in training: nearest slot's model
                m = self.models_[min(self.models_, key=lambda k: abs(k - s))]
            out[slot == s] = m.predict(X[slot == s].drop(columns="slot"))
        return out


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def ridge(alpha: float = 10.0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def gbm_classifier():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def gbm_regressor(loss: str = "absolute_error"):
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=200, l2_regularization=1.0, early_stopping=False,
                                         random_state=0)
