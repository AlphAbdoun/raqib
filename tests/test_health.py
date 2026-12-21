from __future__ import annotations

import numpy as np
import pytest

from raqib.health import DriftReference, HealthModel


def healthy(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 1, (n, 2))
    mixing = np.array([[1.0, 0.5, 0.0, 0.3, 0.2], [0.0, 0.4, 1.0, -0.2, 0.1]])
    return latent @ mixing + rng.normal(0, 0.05, (n, 5))


def test_healthy_readings_stay_under_the_alarm_line():
    model = HealthModel.fit(healthy(4000))
    scores = model.score(healthy(2000, seed=1))
    assert np.mean(scores > 1) < 0.03
    assert 1 <= len(model.variances) <= 5


def test_a_broken_correlation_is_flagged():
    model = HealthModel.fit(healthy(4000))
    reading = healthy(1, seed=2)
    broken = reading.copy()
    broken[0, 4] += 1.0
    assert model.score(broken)[0] > 3 * model.score(reading)[0]
    assert model.score(broken)[0] > 1


def test_health_model_round_trip():
    model = HealthModel.fit(healthy(500))
    again = HealthModel.from_dict(model.to_dict())
    np.testing.assert_allclose(model.score(healthy(10, 3)), again.score(healthy(10, 3)))


def test_psi_is_small_for_same_data_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    reference = DriftReference.fit(rng.normal(0, 1, (5000, 2)), ["a", "b"])
    same = reference.psi(rng.normal(0, 1, (1000, 2)))
    shifted = reference.psi(np.column_stack([rng.normal(0, 1, 1000), rng.normal(1.0, 1, 1000)]))
    assert max(same.values()) < 0.05
    assert shifted["a"] < 0.05 and shifted["b"] > 0.2


def test_drift_round_trip():
    reference = DriftReference.fit(np.random.default_rng(1).normal(size=(300, 3)), ["x", "y", "z"])
    again = DriftReference.from_dict(reference.to_dict())
    data = np.random.default_rng(2).normal(size=(50, 3))
    assert again.psi(data) == pytest.approx(reference.psi(data))
