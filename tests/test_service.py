from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import synthetic_fleet
from raqib.api import create_app
from raqib.experiment import RunConfig, run
from raqib.fleet import AlertRules
from raqib.predictor import Predictor
from raqib.replay import batches, replay


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    everything = synthetic_fleet(units=30, seed=11)
    fleet = everything[everything.unit <= 24]
    test = everything[everything.unit > 24].assign(unit=lambda f: f.unit - 24)
    fleet.to_csv(root / "train_FD001.txt", sep=" ", header=False, index=False)
    test.to_csv(root / "test_FD001.txt", sep=" ", header=False, index=False)
    (root / "RUL_FD001.txt").write_text("0\n" * 6)
    folder = root / "models" / "FD001_gbm"
    run(RunConfig(dataset="FD001", model="gbm", window=20), root, folder)
    return folder, test


def new_client(model_dir) -> TestClient:
    return TestClient(create_app(Predictor.load(model_dir[0]), AlertRules(drift_min_readings=50)))


@pytest.fixture
def client(model_dir):
    return new_client(model_dir)


@pytest.fixture(scope="module")
def played(model_dir):
    """A service that has received every cycle of the test engines, run to failure."""
    client = new_client(model_dir)
    replay(model_dir[1], lambda batch: client.post("/readings", json={"readings": batch}).raise_for_status())
    return client


def test_model_folder_has_everything_serving_needs(model_dir):
    folder, _ = model_dir
    assert {p.name for p in folder.iterdir()} == {"pipeline.json", "baseline.joblib", "monitors.json"}
    predictor = Predictor.load(folder)
    assert predictor.window == 20 and predictor.health is not None


def test_health_reports_the_model(client):
    body = client.get("/health").json()
    assert body["model"] == "gbm" and body["window"] == 20 and body["engines"] == 0


def test_replaying_engines_to_failure_raises_alerts(played):
    client = played
    engines = client.get("/engines").json()
    assert len(engines) == 6
    assert engines == sorted(engines, key=lambda e: e["rul"])
    assert all(e["low"] <= e["rul"] <= e["high"] for e in engines)
    assert sum(e["rul"] < 30 for e in engines) >= 4

    alerts = client.get("/alerts").json()
    assert len({a["engine"] for a in alerts if a["kind"] == "rul"}) >= 4
    assert {a["engine"] for a in alerts if a["kind"] == "anomaly"} == set(range(1, 7))
    assert any(a["severity"] == "critical" for a in alerts)

    detail = client.get("/engines/1", params={"recent": 30}).json()
    assert (
        len(detail["cycles"]) == 30
        and detail["trend"][-1]["rul"] == engines[[e["engine"] for e in engines].index(1)]["rul"]
    )
    assert detail["trend"][0]["rul"] > detail["trend"][-1]["rul"]


def test_health_score_rises_with_wear(played):
    trend = played.get("/engines/2").json()["trend"]
    early = sum(t["anomaly"] for t in trend[:20]) / 20
    late = sum(t["anomaly"] for t in trend[-5:]) / 5
    assert late > 3 * early


def test_out_of_order_cycles_are_refused_and_repeats_ignored(client, model_dir):
    _, test = model_dir
    first = next(batches(test))
    assert client.post("/readings", json={"readings": first}).status_code == 200
    assert client.post("/readings", json={"readings": first}).json() == {"assessed": {}}
    later = next(b for i, b in enumerate(batches(test)) if i == 5)
    client.post("/readings", json={"readings": later})
    old = dict(first[0], cycle=2)
    assert client.post("/readings", json={"readings": [old]}).status_code == 409


def test_bad_readings_are_rejected(client):
    reading = {"engine": 1, "cycle": 1, "settings": [0, 0, 100], "sensors": {"s1": 1.0}}
    response = client.post("/readings", json={"readings": [reading]})
    assert response.status_code == 422
    assert "missing sensors" in response.text


def test_drift_is_reported_once_enough_readings_arrive(played):
    drift = played.get("/drift").json()
    assert drift["ready"] is True and drift["readings"] > 50
    assert all(value >= 0 for value in drift["psi"].values())


def test_acknowledge_and_reset(played):
    client = played
    alert = client.get("/alerts").json()[0]
    assert client.post(f"/alerts/{alert['id']}/ack").json()["acknowledged"] is True
    assert client.post("/alerts/99999/ack").status_code == 404
    assert client.delete(f"/engines/{alert['engine']}").status_code == 204
    assert client.get(f"/engines/{alert['engine']}").status_code == 404
    assert all(a["engine"] != alert["engine"] for a in client.get("/alerts").json())


def test_drift_waits_for_enough_readings(client):
    assert client.get("/drift").json()["ready"] is False


def test_replay_staggers_engine_start_times(model_dir):
    _, test = model_dir
    first = next(batches(test, engines=3, start_spread=10))
    assert [r["engine"] for r in first] == [1]
