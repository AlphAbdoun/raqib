"""Anomaly scoring against healthy behaviour, and drift checks against the training data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The first cycles of every training engine, before wear shows, define healthy behaviour.
HEALTHY_RUL = 125.0


@dataclass
class HealthModel:
    """PCA monitoring as used in process control. Healthy cycles span a low-dimensional subspace;
    T2 measures how far a reading moves inside it, SPE how far it leaves it. Each score is
    divided by its 99th percentile on held-back healthy cycles, so 1.0 is the alarm line."""

    mean: np.ndarray
    components: np.ndarray
    variances: np.ndarray
    t2_limit: float
    spe_limit: float

    @classmethod
    def fit(cls, healthy: np.ndarray, variance_kept: float = 0.9, seed: int = 0) -> HealthModel:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(healthy))
        cut = int(len(order) * 0.8)
        train, check = healthy[order[:cut]], healthy[order[cut:]]
        mean = train.mean(axis=0)
        _, singular, vt = np.linalg.svd(train - mean, full_matrices=False)
        variances = singular**2 / (len(train) - 1)
        keep = int(np.searchsorted(np.cumsum(variances) / variances.sum(), variance_kept) + 1)
        model = cls(mean, vt[:keep], variances[:keep], 1.0, 1.0)
        t2, spe = model._raw(check)
        model.t2_limit = float(np.quantile(t2, 0.99))
        model.spe_limit = float(np.quantile(spe, 0.99))
        return model

    def _raw(self, readings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        centred = np.atleast_2d(readings) - self.mean
        scores = centred @ self.components.T
        t2 = (scores**2 / self.variances).sum(axis=1)
        residual = centred - scores @ self.components
        return t2, (residual**2).sum(axis=1)

    def score(self, readings: np.ndarray) -> np.ndarray:
        t2, spe = self._raw(readings)
        return np.maximum(t2 / self.t2_limit, spe / self.spe_limit)

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "components": self.components.tolist(),
            "variances": self.variances.tolist(),
            "t2_limit": self.t2_limit,
            "spe_limit": self.spe_limit,
        }

    @classmethod
    def from_dict(cls, data: dict) -> HealthModel:
        return cls(
            np.asarray(data["mean"]),
            np.asarray(data["components"]),
            np.asarray(data["variances"]),
            float(data["t2_limit"]),
            float(data["spe_limit"]),
        )


@dataclass
class DriftReference:
    """Training distribution of each normalised sensor in ten equal-mass bins, compared to recent
    readings with the population stability index. Above 0.2 is the usual sign of a real shift."""

    sensors: list[str]
    edges: np.ndarray
    expected: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, sensors: list[str], bins: int = 10) -> DriftReference:
        edges = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1], axis=0).T
        expected = np.stack([_shares(values[:, j], edges[j]) for j in range(values.shape[1])])
        return cls(sensors, edges, expected)

    def psi(self, values: np.ndarray) -> dict[str, float]:
        result = {}
        for j, sensor in enumerate(self.sensors):
            actual = _shares(values[:, j], self.edges[j])
            expected = self.expected[j]
            result[sensor] = round(float(np.sum((actual - expected) * np.log(actual / expected))), 4)
        return result

    def to_dict(self) -> dict:
        return {"sensors": self.sensors, "edges": self.edges.tolist(), "expected": self.expected.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> DriftReference:
        return cls(list(data["sensors"]), np.asarray(data["edges"]), np.asarray(data["expected"]))


def _shares(column: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, column, side="right"), minlength=len(edges) + 1)
    return np.clip(counts / max(len(column), 1), 1e-4, None)
