"""Split conformal calibration of RUL intervals, per band of predicted RUL."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_PER_BAND = 50


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    """The ceil((n + 1) * coverage)-th smallest score, which guarantees the coverage on exchangeable data."""
    ordered = np.sort(scores)
    k = min(len(ordered), int(np.ceil((len(ordered) + 1) * coverage)))
    return float(ordered[k - 1])


@dataclass
class Calibrator:
    """Conformalised quantile regression with one correction per band of the point prediction.

    A single correction is dominated by healthy engines, whose capped target sits at the top of
    the range and is easy to cover, so engines near failure end up under-covered. Calibrating
    each band separately (a Mondrian split) gives each band its own guarantee.
    """

    coverage: float = 0.8
    edges: tuple[float, ...] = (40.0, 80.0)
    widen: list[float] = field(default_factory=list)

    def _bands(self, point: np.ndarray) -> np.ndarray:
        return np.digitize(point, self.edges)

    def fit(self, point: np.ndarray, low: np.ndarray, high: np.ndarray, true: np.ndarray) -> Calibrator:
        scores = np.maximum(low - true, true - high)
        overall = conformal_quantile(scores, self.coverage)
        bands = self._bands(point)
        self.widen = []
        for band in range(len(self.edges) + 1):
            inside = scores[bands == band]
            self.widen.append(conformal_quantile(inside, self.coverage) if len(inside) >= MIN_PER_BAND else overall)
        return self

    def apply(self, point: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.widen:
            return low, high
        shift = np.asarray(self.widen)[self._bands(point)]
        return low - shift, high + shift

    def to_dict(self) -> dict:
        return {"coverage": self.coverage, "edges": list(self.edges), "widen": self.widen}

    @classmethod
    def from_dict(cls, data: dict) -> Calibrator:
        return cls(data["coverage"], tuple(data["edges"]), list(data["widen"]))
