"""NASA C-MAPSS turbofan degradation data: loading, checksums and training targets."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ("FD001", "FD002", "FD003", "FD004")
SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]

# Cycles before which degradation is not visible in the sensors; the usual piecewise-linear target.
DEFAULT_RUL_CAP = 125

DEFAULT_SOURCE = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
CHECKSUMS = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


class ChecksumError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(target: Path, source: str = DEFAULT_SOURCE) -> list[Path]:
    """Download any missing file and verify every file against the published checksums."""
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, expected in CHECKSUMS.items():
        path = target / name
        if not path.exists():
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{source}/{name}", partial)
            partial.replace(path)
        if sha256(path) != expected:
            raise ChecksumError(f"{name} does not match its checksum")
        paths.append(path)
    return paths


def read_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, engine="c")
    return frame.astype({"unit": "int32", "cycle": "int32"})


@dataclass(frozen=True)
class Split:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series


def load(name: str, root: Path) -> Split:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name}, expected one of {', '.join(DATASETS)}")
    train = read_table(root / f"train_{name}.txt")
    test = read_table(root / f"test_{name}.txt")
    rul = pd.read_csv(root / f"RUL_{name}.txt", header=None).iloc[:, 0].astype("int32")
    rul.index = pd.Index(sorted(test["unit"].unique()), name="unit")
    return Split(name, train, test, rul.rename("rul"))


def add_rul(frame: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP, final_rul: pd.Series | None = None) -> pd.DataFrame:
    """Remaining cycles for every row. Training engines run to failure, so the last cycle has RUL 0;
    test engines stop early and final_rul gives the RUL at their last recorded cycle."""
    last = frame.groupby("unit")["cycle"].transform("max")
    rul = last - frame["cycle"]
    if final_rul is not None:
        rul = rul + frame["unit"].map(final_rul)
    if cap is not None:
        rul = rul.clip(upper=cap)
    return frame.assign(rul=rul.astype("float32"))


def split_units(frame: pd.DataFrame, fraction: float, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole engines, never rows, so no engine leaks into both sides."""
    units = np.array(sorted(frame["unit"].unique()))
    rng = np.random.default_rng(seed)
    held = set(rng.choice(units, size=max(1, round(len(units) * fraction)), replace=False).tolist())
    mask = frame["unit"].isin(held)
    return frame[~mask].copy(), frame[mask].copy()
