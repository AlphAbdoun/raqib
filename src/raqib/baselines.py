"""Tabular baselines on window features: ridge regression and gradient boosting with quantiles."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from raqib.windows import window_features

MODELS = ("ridge", "gbm")


@dataclass
class Baseline:
    """Point model plus, for gbm, two quantile models giving an interval of chosen coverage."""

    kind: str = "gbm"
    interval: float = 0.8
    seed: int = 0
    max_rul: float = 125.0
    models: dict[str, object] = field(default_factory=dict)
    widen: float = 0.0

    def _gbm(self, **loss) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, random_state=self.seed, **loss,
        )  # fmt: skip

    def fit(self, windows: np.ndarray, targets: np.ndarray) -> Baseline:
        if self.kind not in MODELS:
            raise ValueError(f"unknown model {self.kind}")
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

    def calibrate(self, windows: np.ndarray, targets: np.ndarray) -> float:
        """Conformalised quantile regression on engines the model never saw: widen both bounds by
        the score quantile that makes the interval reach its nominal coverage on those engines."""
        if "low" not in self.models:
            return 0.0
        self.widen = 0.0
        raw = self.predict(windows)
        scores = np.maximum(raw["low"] - targets, targets - raw["high"])
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * self.interval) / n)
        self.widen = float(np.quantile(scores, level, method="higher"))
        return self.widen

    def predict(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        features = window_features(windows)
        out = {name: model.predict(features) for name, model in self.models.items()}
        if "low" in out:
            out["low"] = out["low"] - self.widen
            out["high"] = out["high"] + self.widen
        out = {name: np.clip(values, 0, self.max_rul) for name, values in out.items()}
        if "low" in out:
            out["low"] = np.minimum(out["low"], out["point"])
            out["high"] = np.maximum(out["high"], out["point"])
        return out
