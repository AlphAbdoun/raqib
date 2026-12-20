from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import synthetic_fleet
from raqib.data import add_rul
from raqib.deep import CnnNet, LstmNet, SequenceModel, pinball
from raqib.metrics import rmse
from raqib.preprocess import SensorPipeline
from raqib.windows import training_windows


def windows_for(seed: int, units: int = 16):
    frame = add_rul(synthetic_fleet(units=units, seed=seed))
    pipe = SensorPipeline().fit(frame)
    return training_windows(pipe.transform(frame), pipe.sensors, 20)


def test_pinball_matches_its_definition():
    pred, target = torch.tensor([1.0, 3.0]), torch.tensor([2.0, 2.0])
    assert pinball(pred, target, 0.9).item() == pytest.approx((0.9 * 1 + 0.1 * 1) / 2)


@pytest.mark.parametrize("net", [CnnNet, LstmNet])
def test_heads_never_cross(net):
    out = net(channels=5)(torch.randn(64, 20, 5))
    assert out.shape == (64, 3)
    assert (out[:, 1] <= out[:, 0]).all() and (out[:, 0] <= out[:, 2]).all()


@pytest.mark.parametrize("kind", ["cnn", "lstm"])
def test_sequence_models_learn_wear(kind):
    x, y, _ = windows_for(0)
    sx, sy, _ = windows_for(1, units=6)
    tx, ty, _ = windows_for(2, units=8)
    model = SequenceModel(kind, epochs=12, patience=4, batch_size=256, threads=2).fit(x, y, stop=(sx, sy))
    pred = model.predict(tx)
    assert rmse(ty, pred["point"]) < 0.5 * rmse(ty, np.full_like(ty, y.mean()))
    assert model.history and "stop_rmse" in model.history[0]


def test_save_and_load_give_the_same_predictions(tmp_path):
    x, y, _ = windows_for(3, units=6)
    model = SequenceModel("cnn", epochs=2, threads=2).fit(x, y)
    model.calibrate(x, y)
    model.save(tmp_path)
    loaded = SequenceModel.load(tmp_path)
    for key in ("point", "low", "high"):
        np.testing.assert_allclose(model.predict(x[:50])[key], loaded.predict(x[:50])[key], rtol=1e-5)


def test_members_are_averaged_and_saved(tmp_path):
    x, y, _ = windows_for(5, units=5)
    model = SequenceModel("cnn", epochs=2, members=3, threads=2).fit(x, y)
    assert len(model.nets) == 3 and {h["member"] for h in model.history} == {0, 1, 2}
    model.save(tmp_path)
    loaded = SequenceModel.load(tmp_path)
    np.testing.assert_allclose(model.raw(x[:30])["point"], loaded.raw(x[:30])["point"], rtol=1e-5)


def test_training_is_reproducible():
    x, y, _ = windows_for(4, units=5)
    a = SequenceModel("cnn", epochs=2, seed=7, threads=1).fit(x, y).raw(x[:20])["point"]
    b = SequenceModel("cnn", epochs=2, seed=7, threads=1).fit(x, y).raw(x[:20])["point"]
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_predict_needs_a_model():
    with pytest.raises(RuntimeError):
        SequenceModel("lstm").raw(np.zeros((1, 5, 2), dtype=np.float32))
    with pytest.raises(ValueError):
        SequenceModel("transformer")
