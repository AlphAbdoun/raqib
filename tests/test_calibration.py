from __future__ import annotations

import numpy as np

from raqib.calibration import Calibrator, conformal_quantile


def test_conformal_quantile_is_finite_sample_corrected():
    scores = np.arange(1, 11, dtype=float)
    assert conformal_quantile(scores, 0.8) == 9.0
    assert conformal_quantile(scores, 0.99) == 10.0


def test_each_band_gets_its_own_correction():
    rng = np.random.default_rng(0)
    point = np.concatenate([np.full(500, 20.0), np.full(500, 110.0)])
    noise = np.concatenate([rng.normal(0, 10, 500), rng.normal(0, 1, 500)])
    true = point + noise
    calibrator = Calibrator(0.8).fit(point, point - 1, point + 1, true)
    assert calibrator.widen[0] > 5 * max(calibrator.widen[2], 0.1)
    low, high = calibrator.apply(point, point - 1, point + 1)
    for band in (slice(0, 500), slice(500, 1000)):
        inside = (true[band] >= low[band]) & (true[band] <= high[band])
        assert 0.78 <= inside.mean() <= 0.9


def test_small_bands_fall_back_to_the_overall_correction():
    point = np.full(200, 100.0)
    calibrator = Calibrator(0.8).fit(point, point - 1, point + 1, point + np.linspace(-5, 5, 200))
    assert calibrator.widen[0] == calibrator.widen[1] == calibrator.widen[2]


def test_round_trip():
    calibrator = Calibrator(0.9, (30.0,), [1.5, 2.5])
    assert Calibrator.from_dict(calibrator.to_dict()) == calibrator
