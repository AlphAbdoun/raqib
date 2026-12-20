"""What every RUL model offers: fit, calibrate on unseen engines, predict a point and an interval."""

from __future__ import annotations

import numpy as np

from raqib.calibration import Calibrator


class RulModel:
    kind = "base"

    def __init__(self, interval: float = 0.8, seed: int = 0, max_rul: float = 125.0) -> None:
        self.interval = interval
        self.seed = seed
        self.max_rul = max_rul
        self.calibrator: Calibrator | None = None

    def fit(
        self, windows: np.ndarray, targets: np.ndarray, stop: tuple[np.ndarray, np.ndarray] | None = None
    ) -> RulModel:
        raise NotImplementedError

    def raw(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def calibrate(self, windows: np.ndarray, targets: np.ndarray) -> Calibrator | None:
        raw = self.raw(windows)
        if "low" not in raw:
            return None
        self.calibrator = Calibrator(self.interval).fit(raw["point"], raw["low"], raw["high"], targets)
        return self.calibrator

    def predict(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        out = self.raw(windows)
        if "low" in out and self.calibrator is not None:
            out["low"], out["high"] = self.calibrator.apply(out["point"], out["low"], out["high"])
        out = {name: np.clip(values, 0, self.max_rul) for name, values in out.items()}
        if "low" in out:
            out["low"] = np.minimum(out["low"], out["point"])
            out["high"] = np.maximum(out["high"], out["point"])
        return out
