"""Fixed-length windows of cycles per engine, and summary features per window."""

from __future__ import annotations

import numpy as np
import pandas as pd


def smooth(frame: pd.DataFrame, sensors: list[str], alpha: float) -> pd.DataFrame:
    """Causal exponential smoothing per engine: each cycle only sees its own past, so the same
    transform can run on a live stream."""
    if not alpha:
        return frame
    out = frame.sort_values(["unit", "cycle"]).copy()
    out[sensors] = out.groupby("unit", sort=False)[sensors].transform(lambda c: c.ewm(alpha=alpha).mean())
    return out


def _engine_values(frame: pd.DataFrame, sensors: list[str]):
    for unit, engine in frame.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        rul = engine["rul"].to_numpy(np.float32) if "rul" in engine else None
        yield unit, engine[sensors].to_numpy(np.float32), rul


def _pad(values: np.ndarray, length: int) -> np.ndarray:
    """Engines shorter than the window repeat their first cycle, as if idling before the record started."""
    if len(values) >= length:
        return values
    return np.vstack([np.repeat(values[:1], length - len(values), axis=0), values])


def training_windows(
    frame: pd.DataFrame, sensors: list[str], length: int = 30, stride: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One window ending on every cycle of every engine, labelled with the RUL at that cycle.
    Early cycles get padded windows, so the model also learns what a young engine looks like.
    Returns windows (n, length, sensors), targets (n,) and the engine of each window."""
    xs, ys, units = [], [], []
    for unit, values, rul in _engine_values(frame, sensors):
        padded = np.vstack([np.repeat(values[:1], length - 1, axis=0), values])
        view = np.lib.stride_tricks.sliding_window_view(padded, (length, padded.shape[1]))[:, 0]
        picked = np.arange(0, len(values), stride)
        xs.append(view[picked])
        ys.append(rul[picked])
        units.append(np.full(len(picked), unit))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(units)


def last_windows(frame: pd.DataFrame, sensors: list[str], length: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """The most recent window of each engine, which is what a prediction at the cut is made from."""
    xs, units = [], []
    for unit, values, _ in _engine_values(frame, sensors):
        xs.append(_pad(values, length)[-length:])
        units.append(unit)
    return np.stack(xs), np.asarray(units)


def window_features(windows: np.ndarray) -> np.ndarray:
    """Per sensor: last value, mean, spread, least-squares slope and the change over the window."""
    n, length, _ = windows.shape
    t = np.arange(length, dtype=np.float32) - (length - 1) / 2
    slope = np.einsum("t,nts->ns", t, windows) / float((t**2).sum())
    parts = [
        windows[:, -1],
        windows.mean(axis=1),
        windows.std(axis=1),
        slope,
        windows[:, -5:].mean(axis=1) - windows[:, :5].mean(axis=1),
    ]
    return np.concatenate(parts, axis=1).reshape(n, -1)
