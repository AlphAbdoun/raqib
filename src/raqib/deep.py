"""Sequence models on raw windows: a 1D CNN and an LSTM, each with a point and two quantile outputs."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from raqib.base import RulModel
from raqib.calibration import Calibrator

ARCHITECTURES = ("cnn", "lstm")


class _Head(nn.Module):
    """Point estimate plus distances down and up to the interval bounds, kept positive so the
    bounds can never cross the point."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 3))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        out = self.net(features)
        point = out[:, 0]
        return torch.stack([point, point - F.softplus(out[:, 1]), point + F.softplus(out[:, 2])], dim=1)


class CnnNet(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Dropout(dropout),
        )  # fmt: skip
        self.head = _Head(128, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(dim=2), h[:, :, -1]], dim=1))


class LstmNet(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(channels, 64, num_layers=2, batch_first=True, dropout=dropout)
        self.head = _Head(64, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def pinball(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    diff = target - pred
    return torch.mean(torch.maximum(q * diff, (q - 1) * diff))


class SequenceModel(RulModel):
    def __init__(
        self,
        kind: str = "cnn",
        *,
        epochs: int = 40,
        patience: int = 6,
        batch_size: int = 512,
        learning_rate: float = 1e-3,
        dropout: float = 0.2,
        threads: int | None = None,
        members: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if kind not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {kind}")
        self.kind = kind
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size
        self.learning_rate, self.dropout, self.threads = learning_rate, dropout, threads
        self.members = members
        self.nets: list[nn.Module] = []
        self.channels = 0
        self.history: list[dict] = []

    def _build(self, channels: int) -> nn.Module:
        self.channels = channels
        cls = CnnNet if self.kind == "cnn" else LstmNet
        return cls(channels, self.dropout)

    def _loss(self, out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tail = (1 - self.interval) / 2
        return F.mse_loss(out[:, 0], y) + pinball(out[:, 1], y, tail) + pinball(out[:, 2], y, 1 - tail)

    def fit(self, windows, targets, stop=None) -> SequenceModel:
        """Trains members with consecutive seeds; their outputs are averaged, which cuts the
        variance that a single run picks up from its initialisation and the early-stopping set."""
        if self.threads:
            torch.set_num_threads(self.threads)
        self.nets, self.history = [], []
        for member in range(self.members):
            self.nets.append(self._fit_one(windows, targets, stop, self.seed + member, member))
        return self

    def _fit_one(self, windows, targets, stop, seed: int, member: int) -> nn.Module:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = self._build(windows.shape[2])
        optimiser = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=2)
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        # Targets are scaled to [0, 1] so the loss terms stay comparable across RUL caps.
        y = torch.from_numpy(np.asarray(targets, dtype=np.float32) / self.max_rul)

        best_state, best_score, waited = None, np.inf, 0
        for epoch in range(self.epochs):
            started = time.perf_counter()
            net.train()
            order = rng.permutation(len(x))
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = torch.from_numpy(order[start : start + self.batch_size])
                optimiser.zero_grad()
                loss = self._loss(net(x[batch]), y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                total += loss.item() * len(batch)
            entry = {"member": member, "epoch": epoch + 1, "train_loss": round(total / len(x), 5)}
            if stop is not None:
                pred = self._run([net], stop[0])[:, 0]
                score = float(np.sqrt(np.mean((pred - stop[1]) ** 2)))
                scheduler.step(score)
                entry["stop_rmse"] = round(score, 3)
                if score < best_score - 1e-3:
                    best_state, best_score, waited = copy.deepcopy(net.state_dict()), score, 0
                else:
                    waited += 1
            entry["seconds"] = round(time.perf_counter() - started, 2)
            self.history.append(entry)
            if stop is not None and waited >= self.patience:
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        return net

    @torch.no_grad()
    def _run(self, nets: list[nn.Module], windows: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        outs = []
        for net in nets:
            net.eval()
            outs.append(torch.cat([net(x[i : i + 4096]) for i in range(0, len(x), 4096)]).numpy())
        return np.mean(outs, axis=0) * self.max_rul

    def raw(self, windows: np.ndarray) -> dict[str, np.ndarray]:
        if not self.nets:
            raise RuntimeError("fit or load the model first")
        out = self._run(self.nets, windows)
        return {"point": out[:, 0], "low": out[:, 1], "high": out[:, 2]}

    def save(self, folder: Path) -> None:
        if not self.nets:
            raise RuntimeError("nothing to save")
        folder.mkdir(parents=True, exist_ok=True)
        for i, net in enumerate(self.nets):
            torch.save(net.state_dict(), folder / f"weights_{i}.pt")
        meta = {
            "kind": self.kind,
            "channels": self.channels,
            "members": len(self.nets),
            "dropout": self.dropout,
            "interval": self.interval,
            "max_rul": self.max_rul,
            "calibrator": self.calibrator.to_dict() if self.calibrator else None,
        }
        (folder / "model.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> SequenceModel:
        meta = json.loads((folder / "model.json").read_text())
        model = cls(meta["kind"], dropout=meta["dropout"], interval=meta["interval"], max_rul=meta["max_rul"])
        for i in range(meta["members"]):
            net = model._build(meta["channels"])
            net.load_state_dict(torch.load(folder / f"weights_{i}.pt", weights_only=True))
            model.nets.append(net)
        if meta["calibrator"]:
            model.calibrator = Calibrator.from_dict(meta["calibrator"])
        return model
