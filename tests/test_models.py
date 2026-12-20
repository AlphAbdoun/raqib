from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import synthetic_fleet
from raqib.baselines import Baseline
from raqib.cli import main
from raqib.data import add_rul
from raqib.metrics import coverage, nasa_score, report, rmse
from raqib.preprocess import SensorPipeline
from raqib.windows import training_windows


def test_nasa_score_punishes_late_more_than_early():
    true = np.array([50.0])
    assert nasa_score(true, true) == 0
    assert nasa_score(true, true + 10) > nasa_score(true, true - 10)
    assert nasa_score(true, true + 10) == pytest.approx(np.e - 1)


def test_basic_metrics():
    assert rmse(np.array([0, 0]), np.array([3, 4])) == pytest.approx(np.sqrt(12.5))
    assert coverage(np.array([1, 5, 9]), np.array([0, 6, 8]), np.array([2, 7, 10])) == pytest.approx(2 / 3)
    assert set(report(np.zeros(3), np.ones(3))) == {"rmse", "mae", "nasa_score"}


def windows_for(seed: int):
    frame = add_rul(synthetic_fleet(units=16, seed=seed))
    pipe = SensorPipeline().fit(frame)
    return training_windows(pipe.transform(frame), pipe.sensors, 20)


@pytest.mark.parametrize("kind", ["ridge", "gbm"])
def test_baselines_learn_wear(kind):
    x, y, _ = windows_for(0)
    tx, ty, _ = windows_for(1)
    pred = Baseline(kind).fit(x, y).predict(tx)
    assert rmse(ty, pred["point"]) < 0.5 * rmse(ty, np.full_like(ty, y.mean()))
    assert pred["point"].min() >= 0 and pred["point"].max() <= 125


def test_gbm_interval_brackets_the_point_and_covers_most_targets():
    x, y, _ = windows_for(2)
    tx, ty, _ = windows_for(3)
    pred = Baseline("gbm", interval=0.8).fit(x, y).predict(tx)
    assert (pred["low"] <= pred["point"]).all() and (pred["point"] <= pred["high"]).all()
    assert coverage(ty, pred["low"], pred["high"]) > 0.6


def test_unknown_model():
    with pytest.raises(ValueError):
        Baseline("forest")


def test_cli_runs_a_baseline_and_saves_the_record(tmp_path, capsys):
    fleet = synthetic_fleet(units=10, seed=4)
    test = fleet[fleet.cycle <= 60]
    fleet.to_csv(tmp_path / "train_FD001.txt", sep=" ", header=False, index=False)
    test.to_csv(tmp_path / "test_FD001.txt", sep=" ", header=False, index=False)
    (tmp_path / "RUL_FD001.txt").write_text("\n".join(str(60 + 5 * i) for i in range(10)) + "\n")
    runs = tmp_path / "runs"
    assert main(["train", "--data", str(tmp_path), "--model", "ridge", "--window", "15", "--runs", str(runs)]) == 0
    line = json.loads(capsys.readouterr().out.strip())
    assert line["model"] == "ridge" and "rmse" in line
    [saved] = runs.glob("*.json")
    record = json.loads(saved.read_text())
    assert record["config"]["window"] == 15 and "validation" in record


def test_conformal_calibration_reaches_nominal_coverage():
    x, y, _ = windows_for(5)
    cx, cy, _ = windows_for(6)
    tx, ty, _ = windows_for(7)
    model = Baseline("gbm", interval=0.9).fit(x, y)
    before = coverage(ty, *(model.predict(tx)[k] for k in ("low", "high")))
    calibrator = model.calibrate(cx, cy)
    after = coverage(ty, *(model.predict(tx)[k] for k in ("low", "high")))
    assert calibrator is not None and len(calibrator.widen) == 3
    assert after >= before
    assert after > 0.8


def test_ridge_needs_no_calibration():
    x, y, _ = windows_for(8)
    assert Baseline("ridge").fit(x, y).calibrate(x, y) is None
