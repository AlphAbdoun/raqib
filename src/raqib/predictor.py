"""A trained model folder turned into one call: engine history in, RUL, interval and health out."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from raqib.base import RulModel
from raqib.health import DriftReference, HealthModel
from raqib.preprocess import SensorPipeline
from raqib.windows import last_windows, smooth


@dataclass(frozen=True)
class Assessment:
    rul: float
    low: float
    high: float
    anomaly: float


class Predictor:
    def __init__(
        self,
        model: RulModel,
        pipeline: SensorPipeline,
        config: dict,
        health: HealthModel | None = None,
        drift: DriftReference | None = None,
    ) -> None:
        self.model = model
        self.pipeline = pipeline
        self.config = config
        self.health = health
        self.drift = drift

    @property
    def window(self) -> int:
        return int(self.config["window"])

    @property
    def sensors(self) -> list[str]:
        return self.pipeline.sensors

    @classmethod
    def load(cls, folder: Path) -> Predictor:
        folder = Path(folder)
        meta = json.loads((folder / "pipeline.json").read_text())
        if (folder / "baseline.joblib").exists():
            model = joblib.load(folder / "baseline.joblib")
        else:
            from raqib.deep import SequenceModel

            model = SequenceModel.load(folder)
        health = drift = None
        if (folder / "monitors.json").exists():
            monitors = json.loads((folder / "monitors.json").read_text())
            health = HealthModel.from_dict(monitors["health"])
            drift = DriftReference.from_dict(monitors["drift"])
        return cls(model, SensorPipeline.from_dict(meta["pipeline"]), meta["config"], health, drift)

    def normalise(self, history: pd.DataFrame) -> pd.DataFrame:
        return smooth(self.pipeline.transform(history), self.sensors, self.config.get("smooth", 0.0))

    @property
    def history_needed(self) -> int:
        """Cycles to keep per engine: the window alone, or more when smoothing needs a past to settle."""
        return self.window if not self.config.get("smooth") else max(self.window, 200)

    def assess(self, histories: pd.DataFrame) -> dict[int, Assessment]:
        """histories holds the recent cycles of one or more engines in the C-MAPSS column layout."""
        return self.assess_normalised(self.normalise(histories)) if not histories.empty else {}

    def assess_normalised(self, normalised: pd.DataFrame) -> dict[int, Assessment]:
        windows, units = last_windows(normalised, self.sensors, self.window)
        pred = self.model.predict(windows)
        last = normalised.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")
        anomaly = (
            self.health.score(last.loc[units, self.sensors].to_numpy(np.float64))
            if self.health is not None
            else np.zeros(len(units))
        )
        low, high = pred.get("low", pred["point"]), pred.get("high", pred["point"])
        return {
            int(unit): Assessment(
                round(float(pred["point"][i]), 2),
                round(float(low[i]), 2),
                round(float(high[i]), 2),
                round(float(anomaly[i]), 3),
            )
            for i, unit in enumerate(units)
        }
