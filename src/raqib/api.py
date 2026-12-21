"""HTTP service: ingest sensor readings, serve the fleet's RUL, health, alerts and drift."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from raqib import __version__
from raqib.data import SENSORS
from raqib.fleet import AlertRules, EngineState, Fleet, OutOfOrder
from raqib.predictor import Predictor

MAX_BATCH = 5000


class Reading(BaseModel):
    engine: int = Field(ge=1, le=1_000_000)
    cycle: int = Field(ge=1, le=100_000)
    settings: Annotated[list[float], Field(min_length=3, max_length=3)]
    sensors: dict[str, float]

    @field_validator("sensors")
    @classmethod
    def _all_sensors(cls, value: dict[str, float]) -> dict[str, float]:
        missing = [s for s in SENSORS if s not in value]
        if missing:
            raise ValueError(f"missing sensors: {', '.join(missing)}")
        return value


class Batch(BaseModel):
    readings: Annotated[list[Reading], Field(min_length=1, max_length=MAX_BATCH)]


def _engine_summary(state: EngineState) -> dict:
    latest = state.latest
    return {
        "engine": state.unit,
        "cycle": state.cycle,
        "rul": latest.rul if latest else None,
        "low": latest.low if latest else None,
        "high": latest.high if latest else None,
        "anomaly": latest.anomaly if latest else None,
    }


def create_app(predictor: Predictor, rules: AlertRules | None = None, cors: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="Raqib", version=__version__)
    if cors:
        app.add_middleware(CORSMiddleware, allow_origins=cors, allow_methods=["*"], allow_headers=["*"])
    fleet = Fleet(predictor, rules)
    app.state.fleet = fleet

    @app.get("/health")
    def health() -> dict:
        config = predictor.config
        return {
            "status": "ok",
            "version": __version__,
            "model": config["model"],
            "dataset": config["dataset"],
            "window": predictor.window,
            "interval": config["interval"],
            "engines": len(fleet.engines),
        }

    @app.post("/readings")
    def ingest(batch: Batch) -> dict:
        try:
            results = fleet.ingest([r.model_dump() for r in batch.readings])
        except OutOfOrder as error:
            raise HTTPException(409, str(error)) from error
        return {"assessed": {str(unit): asdict(a) for unit, a in results.items()}}

    @app.get("/engines")
    def engines() -> list[dict]:
        return [_engine_summary(state) for state in fleet.ranked()]

    @app.get("/engines/{unit}")
    def engine(unit: int, recent: Annotated[int, Query(ge=1, le=400)] = 100) -> dict:
        state = fleet.engines.get(unit)
        if state is None:
            raise HTTPException(404, f"no engine {unit}")
        rows = list(state.readings)[-recent:]
        sensors = {s: [row[5 + SENSORS.index(s)] for row in rows] for s in predictor.sensors}
        return {
            **_engine_summary(state),
            "trend": state.trend,
            "cycles": [row[1] for row in rows],
            "sensors": sensors,
            "alerts": [asdict(a) for a in fleet.alerts if a.engine == unit],
        }

    @app.delete("/engines/{unit}", status_code=204)
    def reset(unit: int) -> None:
        try:
            fleet.reset(unit)
        except KeyError as error:
            raise HTTPException(404, f"no engine {unit}") from error

    @app.get("/alerts")
    def alerts(active: bool = True) -> list[dict]:
        chosen = [a for a in fleet.alerts if a.cleared is None] if active else fleet.alerts
        order = {"critical": 0, "warning": 1}
        return [asdict(a) for a in sorted(chosen, key=lambda a: (a.acknowledged, order[a.severity], -a.id))]

    @app.post("/alerts/{alert_id}/ack")
    def acknowledge(alert_id: int) -> dict:
        try:
            return asdict(fleet.acknowledge(alert_id))
        except KeyError as error:
            raise HTTPException(404, f"no alert {alert_id}") from error

    @app.get("/drift")
    def drift() -> dict:
        return fleet.drift()

    return app


def app_from_env() -> FastAPI:
    folder = Path(os.environ.get("RAQIB_MODEL", "models/FD001_gbm"))
    origins = [o for o in os.environ.get("RAQIB_CORS", "").split(",") if o]
    return create_app(Predictor.load(folder), cors=origins)
