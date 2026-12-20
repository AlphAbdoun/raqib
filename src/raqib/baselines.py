"""Tabular baselines on window features: ridge regression and gradient boosting with quantiles."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from raqib.base import RulModel
from raqib.windows import window_features

MODELS = ("ridge", "gbm")


class Baseline(RulModel):
    """Point model plus, for gbm, two quantile models whose interval is then conformally calibrated."""

    def __init__(self, kind: str = "gbm", **kwargs) -> None:
        super().__init__(**kwargs)
        if kind not in MODELS:
            raise ValueError(f"unknown model {kind}")
        self.kind = kind
        self.models: dict[str, object] = {}

    def _gbm(self, **loss) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, random_state=self.seed, **loss,
        )  # fmt: skip

    def fit(self, windows, targets, stop=None) -> Baseline:
        features = window_features(windows)
        if self.kind == "ridge":
            self.models = {"point": make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(features, targets)}
            return self
        tail = (1 - self.interval) / 2
        self.models = {
            "point": self._gbm().fit(features, targets),
            "low": self._gbm(loss="quantile", quantile=tail).fit(features, targets),
            "high": self._gbm(loss="quantile", quantile=1 - tail).fit(features, targets),
        }
        return self

    def raw(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        features = window_features(windows)
        return {name: model.predict(features) for name, model in self.models.items()}
