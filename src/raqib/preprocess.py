"""Sensor preprocessing fitted on training engines only, and serialisable for serving."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from raqib.data import SENSORS, SETTINGS

FLAT_STD = 1e-4


@dataclass
class SensorPipeline:
    """Drops sensors that never move, assigns each cycle to an operating condition, then
    standardises every sensor within its condition.

    Engines in FD002 and FD004 switch between six flight conditions that shift the sensors far
    more than wear does, so a global z-score would mostly encode the condition.
    """

    max_conditions: int = 6
    sensors: list[str] = field(default_factory=list)
    centers: np.ndarray | None = None
    means: np.ndarray | None = None
    stds: np.ndarray | None = None

    @property
    def conditions(self) -> int:
        return 0 if self.centers is None else len(self.centers)

    def fit(self, frame: pd.DataFrame) -> SensorPipeline:
        settings = frame[SETTINGS].to_numpy(np.float64)
        self.centers = self._find_conditions(settings)
        labels = self._assign(settings)
        std_within = pd.DataFrame(frame[SENSORS].to_numpy(), columns=SENSORS).groupby(labels).std().fillna(0)
        self.sensors = [s for s in SENSORS if std_within[s].max() > FLAT_STD]
        values = frame[self.sensors].to_numpy(np.float64)
        self.means = np.vstack([values[labels == k].mean(axis=0) for k in range(self.conditions)])
        stds = np.vstack([values[labels == k].std(axis=0) for k in range(self.conditions)])
        self.stds = np.where(stds < FLAT_STD, 1.0, stds)
        return self

    def _find_conditions(self, settings: np.ndarray) -> np.ndarray:
        rounded = np.unique(np.round(settings, 0), axis=0)
        k = min(len(rounded), self.max_conditions)
        if k <= 1:
            return settings.mean(axis=0, keepdims=True)
        model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(settings / self._scale(settings))
        return model.cluster_centers_ * self._scale(settings)

    @staticmethod
    def _scale(settings: np.ndarray) -> np.ndarray:
        spread = settings.std(axis=0)
        return np.where(spread < FLAT_STD, 1.0, spread)

    def _assign(self, settings: np.ndarray) -> np.ndarray:
        assert self.centers is not None
        if len(self.centers) == 1:
            return np.zeros(len(settings), dtype=np.int64)
        scale = self._scale(np.vstack([self.centers, settings]))
        distances = (((settings[:, None, :] - self.centers[None]) / scale) ** 2).sum(axis=2)
        return distances.argmin(axis=1)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.means is None or self.stds is None:
            raise RuntimeError("fit the pipeline first")
        labels = self._assign(frame[SETTINGS].to_numpy(np.float64))
        values = (frame[self.sensors].to_numpy(np.float64) - self.means[labels]) / self.stds[labels]
        out = frame[["unit", "cycle"]].copy()
        out[self.sensors] = values.astype(np.float32)
        out["condition"] = labels.astype(np.int8)
        if "rul" in frame:
            out["rul"] = frame["rul"].to_numpy()
        return out

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def to_dict(self) -> dict:
        assert self.centers is not None and self.means is not None and self.stds is not None
        return {
            "max_conditions": self.max_conditions,
            "sensors": self.sensors,
            "centers": self.centers.tolist(),
            "means": self.means.tolist(),
            "stds": self.stds.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> SensorPipeline:
        return cls(
            max_conditions=data["max_conditions"],
            sensors=list(data["sensors"]),
            centers=np.asarray(data["centers"], dtype=np.float64),
            means=np.asarray(data["means"], dtype=np.float64),
            stds=np.asarray(data["stds"], dtype=np.float64),
        )
