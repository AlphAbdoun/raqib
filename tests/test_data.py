from __future__ import annotations

import pandas as pd
import pytest

from conftest import synthetic_fleet
from raqib.data import CHECKSUMS, ChecksumError, add_rul, fetch, load, read_table, split_units


def test_training_rul_counts_down_to_zero_and_is_capped(fleet):
    frame = add_rul(fleet, cap=125)
    one = frame[frame.unit == 1]
    assert one.rul.iloc[-1] == 0
    assert one.rul.max() == 125
    assert (one.rul.diff().dropna() <= 0).all()


def test_test_rul_adds_the_cycles_left_after_the_cut(fleet):
    cut = fleet[fleet.cycle <= 50]
    final = pd.Series({u: 30 for u in cut.unit.unique()})
    frame = add_rul(cut, cap=None, final_rul=final)
    assert frame[frame.unit == 1].rul.tolist()[-3:] == [32, 31, 30]


def test_split_keeps_whole_engines(fleet):
    train, held = split_units(fleet, 0.25, seed=1)
    assert set(train.unit).isdisjoint(held.unit)
    assert len(train) + len(held) == len(fleet)
    assert held.unit.nunique() == 3


def write_split(root, name="FD001"):
    fleet = synthetic_fleet(units=4)
    test = fleet[fleet.cycle <= 40]
    for kind, frame in (("train", fleet), ("test", test)):
        frame.to_csv(root / f"{kind}_{name}.txt", sep=" ", header=False, index=False)
    (root / f"RUL_{name}.txt").write_text("10\n20\n30\n40\n")


def test_load_reads_the_published_layout(tmp_path):
    write_split(tmp_path)
    split = load("FD001", tmp_path)
    assert split.train.unit.nunique() == 4
    assert split.test_rul.loc[3] == 30
    assert list(read_table(tmp_path / "test_FD001.txt").columns[:2]) == ["unit", "cycle"]


def test_load_rejects_unknown_set(tmp_path):
    with pytest.raises(ValueError):
        load("FD009", tmp_path)


def test_fetch_refuses_a_tampered_file(tmp_path):
    for name in CHECKSUMS:
        (tmp_path / name).write_text("tampered")
    with pytest.raises(ChecksumError):
        fetch(tmp_path, source="https://invalid.invalid")
