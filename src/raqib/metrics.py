"""Scores for RUL predictions."""

from __future__ import annotations

import numpy as np


def rmse(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def mae(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))


def nasa_score(true: np.ndarray, pred: np.ndarray) -> float:
    """PHM 2008 challenge score. A late prediction (pred > true) is costlier than an early one,
    because it means maintenance after the failure: exp(d/10) - 1 against exp(-d/13) - 1."""
    d = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def coverage(true: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    true = np.asarray(true)
    return float(np.mean((true >= np.asarray(low)) & (true <= np.asarray(high))))


def mean_width(low: np.ndarray, high: np.ndarray) -> float:
    return float(np.mean(np.asarray(high) - np.asarray(low)))


def report(true: np.ndarray, pred: np.ndarray, low: np.ndarray | None = None, high: np.ndarray | None = None) -> dict:
    result = {"rmse": rmse(true, pred), "mae": mae(true, pred), "nasa_score": nasa_score(true, pred)}
    if low is not None and high is not None:
        result["coverage"] = coverage(true, low, high)
        result["interval_width"] = mean_width(low, high)
    return {k: round(v, 4) for k, v in result.items()}
