"""One reproducible training run: fit on training engines, score on validation and test engines."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from raqib.baselines import Baseline
from raqib.data import DEFAULT_RUL_CAP, add_rul, load, split_units
from raqib.metrics import report
from raqib.preprocess import SensorPipeline
from raqib.windows import last_windows, training_windows


@dataclass(frozen=True)
class RunConfig:
    dataset: str = "FD001"
    model: str = "gbm"
    window: int = 30
    rul_cap: int = DEFAULT_RUL_CAP
    validation: float = 0.2
    interval: float = 0.8
    seed: int = 0


def run(config: RunConfig, data_root: Path) -> dict:
    started = time.perf_counter()
    split = load(config.dataset, data_root)
    labelled = add_rul(split.train, cap=config.rul_cap)
    fit_part, held_part = split_units(labelled, config.validation, seed=config.seed)

    pipe = SensorPipeline().fit(fit_part)
    x, y, _ = training_windows(pipe.transform(fit_part), pipe.sensors, config.window)
    model = Baseline(config.model, interval=config.interval, seed=config.seed, max_rul=config.rul_cap).fit(x, y)

    held = pipe.transform(held_part)
    hx, hy, hunits = training_windows(held, pipe.sensors, config.window)
    # Half the held-out engines calibrate the interval, the other half check it.
    calib = np.isin(hunits, np.unique(hunits)[::2])
    widen = model.calibrate(hx[calib], hy[calib])
    validation = _score(model, hx[~calib], hy[~calib])

    tx, units = last_windows(pipe.transform(split.test), pipe.sensors, config.window)
    true = np.minimum(split.test_rul.loc[units].to_numpy(np.float64), config.rul_cap)
    test = _score(model, tx, true)

    return {
        "config": asdict(config),
        "sensors": pipe.sensors,
        "conditions": pipe.conditions,
        "train_windows": int(len(x)),
        "interval_widen": round(widen, 3),
        "validation": validation,
        "test": test,
        "seconds": round(time.perf_counter() - started, 2),
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _score(model: Baseline, windows: np.ndarray, true: np.ndarray) -> dict:
    pred = model.predict(windows)
    return report(true, pred["point"], pred.get("low"), pred.get("high"))


def save(record: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cfg = record["config"]
    stamp = record["finished"].replace(":", "").replace("-", "")
    path = folder / f"{stamp}_{cfg['dataset']}_{cfg['model']}_w{cfg['window']}_s{cfg['seed']}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path
