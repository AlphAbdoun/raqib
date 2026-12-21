"""One reproducible training run: fit on training engines, score on validation and test engines."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np

from raqib.base import RulModel
from raqib.baselines import MODELS as BASELINES
from raqib.baselines import Baseline
from raqib.data import DEFAULT_RUL_CAP, add_rul, load, split_units
from raqib.health import HEALTHY_RUL, DriftReference, HealthModel
from raqib.metrics import report
from raqib.preprocess import SensorPipeline
from raqib.windows import last_windows, smooth, training_windows


@dataclass(frozen=True)
class RunConfig:
    dataset: str = "FD001"
    model: str = "gbm"
    window: int = 30
    rul_cap: int = DEFAULT_RUL_CAP
    validation: float = 0.3
    interval: float = 0.8
    seed: int = 0
    epochs: int = 40
    members: int = 1
    smooth: float = 0.0


def make_model(config: RunConfig) -> RulModel:
    common = {"interval": config.interval, "seed": config.seed, "max_rul": config.rul_cap}
    if config.model in BASELINES:
        return Baseline(config.model, **common)
    from raqib.deep import ARCHITECTURES, SequenceModel

    if config.model in ARCHITECTURES:
        return SequenceModel(config.model, epochs=config.epochs, members=config.members, **common)
    raise ValueError(f"unknown model {config.model}")


def roles(units: np.ndarray) -> dict[str, np.ndarray]:
    """Held-out engines take turns: one third stops training, one third calibrates the interval,
    one third checks the calibrated model. No engine serves two roles."""
    ordered = np.unique(units)
    return {name: np.isin(units, ordered[i::3]) for i, name in enumerate(("stop", "calibrate", "check"))}


def run(config: RunConfig, data_root: Path, model_dir: Path | None = None) -> dict:
    started = time.perf_counter()
    split = load(config.dataset, data_root)
    labelled = add_rul(split.train, cap=config.rul_cap)
    fit_part, held_part = split_units(labelled, config.validation, seed=config.seed)

    pipe = SensorPipeline().fit(fit_part)

    def prepare(frame):
        return smooth(pipe.transform(frame), pipe.sensors, config.smooth)

    x, y, _ = training_windows(prepare(fit_part), pipe.sensors, config.window)
    hx, hy, hunits = training_windows(prepare(held_part), pipe.sensors, config.window)
    part = roles(hunits)

    model = make_model(config).fit(x, y, stop=(hx[part["stop"]], hy[part["stop"]]))
    calibrator = model.calibrate(hx[part["calibrate"]], hy[part["calibrate"]])
    validation = _score(model, hx[part["check"]], hy[part["check"]])

    tx, units = last_windows(prepare(split.test), pipe.sensors, config.window)
    true = np.minimum(split.test_rul.loc[units].to_numpy(np.float64), config.rul_cap)
    test = _score(model, tx, true)

    if model_dir is not None:
        save_model(model, pipe, config, model_dir)
        save_monitors(prepare(fit_part), pipe.sensors, model_dir)

    return {
        "config": asdict(config),
        "sensors": pipe.sensors,
        "conditions": pipe.conditions,
        "train_windows": int(len(x)),
        "interval_widen": [round(w, 3) for w in calibrator.widen] if calibrator else None,
        "history": getattr(model, "history", None),
        "validation": validation,
        "test": test,
        "seconds": round(time.perf_counter() - started, 2),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def save_model(model: RulModel, pipe: SensorPipeline, config: RunConfig, folder: Path) -> Path:
    """Everything serving needs: the fitted preprocessing, the window length and the model."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pipeline.json").write_text(
        json.dumps({"pipeline": pipe.to_dict(), "config": asdict(config)}, indent=2) + "\n"
    )
    if isinstance(model, Baseline):
        joblib.dump(model, folder / "baseline.joblib")
    else:
        model.save(folder)
    return folder


def save_monitors(frame, sensors: list[str], folder: Path) -> None:
    """Health and drift references from the training engines, stored next to the model."""
    values = frame[sensors].to_numpy(np.float64)
    healthy = values[frame["rul"].to_numpy() >= HEALTHY_RUL]
    (folder / "monitors.json").write_text(
        json.dumps(
            {"health": HealthModel.fit(healthy).to_dict(), "drift": DriftReference.fit(values, sensors).to_dict()}
        )
        + "\n"
    )


def _score(model: RulModel, windows: np.ndarray, true: np.ndarray) -> dict:
    pred = model.predict(windows)
    return report(true, pred["point"], pred.get("low"), pred.get("high"))


def save(record: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cfg = record["config"]
    stamp = record["finished"].replace(":", "").replace("-", "")
    path = folder / f"{stamp}_{cfg['dataset']}_{cfg['model']}_w{cfg['window']}_s{cfg['seed']}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path
