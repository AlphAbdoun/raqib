from __future__ import annotations

import numpy as np
import pytest

from conftest import synthetic_fleet
from raqib.data import add_rul
from raqib.preprocess import SensorPipeline
from raqib.windows import last_windows, training_windows, window_features


def test_flat_sensors_are_dropped(fleet):
    pipe = SensorPipeline().fit(fleet)
    assert {"s1", "s5", "s16"}.isdisjoint(pipe.sensors)
    assert "s2" in pipe.sensors


def test_conditions_are_found_and_removed():
    fleet = synthetic_fleet(units=10, conditions=6, seed=3)
    pipe = SensorPipeline()
    out = pipe.fit_transform(fleet)
    assert pipe.conditions == 6
    noise_only = [s for s in pipe.sensors if s not in {"s2", "s3", "s7", "s11"}]
    by_condition = out.groupby("condition")[noise_only].mean().abs().to_numpy()
    assert by_condition.max() < 0.05
    raw_spread = fleet.groupby(fleet["op1"].round(0))[noise_only].mean().std().mean()
    assert raw_spread > 1


def test_single_condition_set():
    pipe = SensorPipeline().fit(synthetic_fleet(conditions=1))
    assert pipe.conditions == 1


def test_round_trip_gives_identical_output(fleet):
    pipe = SensorPipeline().fit(fleet)
    again = SensorPipeline.from_dict(pipe.to_dict())
    np.testing.assert_allclose(pipe.transform(fleet)[pipe.sensors], again.transform(fleet)[pipe.sensors])


def test_transform_needs_fit(fleet):
    with pytest.raises(RuntimeError):
        SensorPipeline().transform(fleet)


def test_training_windows_line_up_with_targets(fleet):
    frame = add_rul(fleet, cap=None)
    frame = frame.assign(marker=frame["rul"])
    x, y, units = training_windows(frame, ["marker"], length=10)
    assert x.shape[1:] == (10, 1)
    np.testing.assert_array_equal(x[:, -1, 0], y)
    assert len(x) == len(frame)
    assert set(units) == set(frame.unit)


def test_short_engines_are_padded_with_their_first_cycle(fleet):
    short = add_rul(fleet[fleet.cycle <= 4], cap=None)
    x, units = last_windows(short.assign(c=short.cycle.astype("float32")), ["c"], length=6)
    assert x[0, :, 0].tolist() == [1, 1, 1, 2, 3, 4]
    assert len(units) == fleet.unit.nunique()


def test_window_features_capture_trend():
    rising = np.linspace(0, 1, 20, dtype=np.float32)[None, :, None]
    flat = np.zeros((1, 20, 1), dtype=np.float32)
    features = window_features(np.concatenate([rising, flat]))
    assert features.shape == (2, 5)
    assert features[0, 3] > 0 and features[1, 3] == 0


def test_smoothing_is_causal_and_per_engine(fleet):
    from raqib.windows import smooth

    frame = fleet[["unit", "cycle", "s2"]].copy()
    smoothed = smooth(frame, ["s2"], 0.3)
    one = smoothed[smoothed.unit == 1]["s2"].to_numpy()
    raw = frame[frame.unit == 1]["s2"].to_numpy()
    assert one[0] == raw[0]
    cut = smooth(frame[frame.cycle <= 30], ["s2"], 0.3)
    np.testing.assert_allclose(cut[cut.unit == 1]["s2"].to_numpy(), one[:30])
    assert smooth(frame, ["s2"], 0.0) is frame
