"""Live state of a fleet: recent readings per engine, latest assessments, alerts and drift."""

from __future__ import annotations

import itertools
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from raqib.data import COLUMNS, SENSORS
from raqib.predictor import Assessment, Predictor


@dataclass(frozen=True)
class AlertRules:
    rul_warning: float = 30.0
    rul_critical: float = 15.0
    anomaly_limit: float = 1.0
    anomaly_cycles: int = 3
    drift_limit: float = 0.2
    drift_min_readings: int = 500


@dataclass
class Alert:
    id: int
    engine: int
    kind: str
    severity: str
    message: str
    cycle: int
    raised: str
    acknowledged: bool = False
    cleared: str | None = None


@dataclass
class EngineState:
    unit: int
    readings: deque = field(default_factory=lambda: deque(maxlen=400))
    trend: list[dict] = field(default_factory=list)
    latest: Assessment | None = None
    anomaly_streak: int = 0

    @property
    def cycle(self) -> int:
        return int(self.readings[-1][1]) if self.readings else 0


class OutOfOrder(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Fleet:
    """Thread-safe so the web server can ingest and read at the same time."""

    def __init__(self, predictor: Predictor, rules: AlertRules | None = None, drift_window: int = 2000) -> None:
        self.predictor = predictor
        self.rules = rules or AlertRules()
        self.engines: dict[int, EngineState] = {}
        self.alerts: list[Alert] = []
        self._ids = itertools.count(1)
        self._recent: deque = deque(maxlen=drift_window)
        self._lock = threading.RLock()

    def ingest(self, readings: list[dict]) -> dict[int, Assessment]:
        """Each reading: engine, cycle, settings (3 values) and sensors (s1 to s21). Cycles must
        increase per engine; a repeated cycle is ignored so a retried batch does no harm."""
        with self._lock:
            touched: set[int] = set()
            for reading in sorted(readings, key=lambda r: (r["engine"], r["cycle"])):
                state = self.engines.setdefault(reading["engine"], EngineState(reading["engine"]))
                if reading["cycle"] == state.cycle:
                    continue
                if reading["cycle"] < state.cycle:
                    raise OutOfOrder(f"engine {reading['engine']} is at cycle {state.cycle}, got {reading['cycle']}")
                sensors = reading["sensors"]
                state.readings.append(
                    [reading["engine"], reading["cycle"], *reading["settings"], *(sensors[s] for s in SENSORS)]
                )
                touched.add(state.unit)
            if not touched:
                return {}
            keep = self.predictor.history_needed
            frame = pd.DataFrame(
                [row for unit in sorted(touched) for row in list(self.engines[unit].readings)[-keep:]],
                columns=COLUMNS,
            ).astype({"unit": "int32", "cycle": "int32"})
            normalised = self.predictor.normalise(frame)
            results = self.predictor.assess_normalised(normalised)
            self._remember_for_drift(normalised, readings)
            for unit, assessment in results.items():
                self._update(self.engines[unit], assessment)
            return results

    def _remember_for_drift(self, normalised: pd.DataFrame, readings: list[dict]) -> None:
        if self.predictor.drift is None:
            return
        fresh = {(r["engine"], r["cycle"]) for r in readings}
        mask = [(u, c) in fresh for u, c in zip(normalised["unit"], normalised["cycle"], strict=True)]
        self._recent.extend(normalised.loc[mask, self.predictor.sensors].to_numpy(np.float64))

    def _update(self, state: EngineState, assessment: Assessment) -> None:
        state.latest = assessment
        state.trend.append({"cycle": state.cycle, **asdict(assessment)})
        del state.trend[:-500]
        rules = self.rules
        state.anomaly_streak = state.anomaly_streak + 1 if assessment.anomaly > rules.anomaly_limit else 0

        left = round(assessment.rul)
        remaining = f"About {left} cycle{'' if left == 1 else 's'} left"
        if assessment.rul <= rules.rul_critical:
            self._raise(state, "rul", "critical", f"{remaining}: plan maintenance now")
        elif assessment.rul <= rules.rul_warning:
            self._raise(state, "rul", "warning", f"{remaining}: schedule maintenance")
        else:
            self._clear(state.unit, "rul")

        if state.anomaly_streak >= rules.anomaly_cycles:
            self._raise(
                state, "anomaly", "warning",
                f"Sensor pattern outside healthy behaviour for {state.anomaly_streak} cycles",
            )  # fmt: skip
        elif state.anomaly_streak == 0:
            self._clear(state.unit, "anomaly")

    def _active(self, unit: int, kind: str) -> Alert | None:
        return next((a for a in self.alerts if a.engine == unit and a.kind == kind and a.cleared is None), None)

    def _raise(self, state: EngineState, kind: str, severity: str, message: str) -> None:
        current = self._active(state.unit, kind)
        if current is not None and current.severity == severity:
            current.message = message
            return
        if current is not None:
            current.cleared = _now()
        self.alerts.append(Alert(next(self._ids), state.unit, kind, severity, message, state.cycle, _now()))

    def _clear(self, unit: int, kind: str) -> None:
        if (current := self._active(unit, kind)) is not None:
            current.cleared = _now()

    def acknowledge(self, alert_id: int) -> Alert:
        with self._lock:
            for alert in self.alerts:
                if alert.id == alert_id:
                    alert.acknowledged = True
                    return alert
            raise KeyError(alert_id)

    def reset(self, unit: int) -> None:
        """After maintenance an engine starts a new life; its history and alerts no longer apply."""
        with self._lock:
            if self.engines.pop(unit, None) is None:
                raise KeyError(unit)
            for alert in self.alerts:
                if alert.engine == unit and alert.cleared is None:
                    alert.cleared = _now()

    def drift(self) -> dict:
        with self._lock:
            reference = self.predictor.drift
            enough = len(self._recent) >= self.rules.drift_min_readings
            if reference is None or not enough:
                return {"readings": len(self._recent), "ready": False, "psi": {}, "drifting": []}
            psi = reference.psi(np.asarray(self._recent))
            drifting = sorted((s for s, v in psi.items() if v > self.rules.drift_limit), key=lambda s: -psi[s])
            return {"readings": len(self._recent), "ready": True, "psi": psi, "drifting": drifting}

    def ranked(self) -> list[EngineState]:
        """Engines with a prediction, closest to failure first."""
        with self._lock:
            ready = [e for e in self.engines.values() if e.latest is not None]
            return sorted(ready, key=lambda e: (e.latest.rul, -e.latest.anomaly))
