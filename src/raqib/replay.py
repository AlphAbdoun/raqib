"""Stream recorded engines to the service cycle by cycle, as a fleet would report them."""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable, Iterator

import pandas as pd

from raqib.data import SENSORS, SETTINGS


def batches(frame: pd.DataFrame, engines: int | None = None, start_spread: int = 0) -> Iterator[list[dict]]:
    """One batch per fleet tick. With start_spread, engine k starts k * start_spread ticks late,
    so a replay shows engines at different points of their life at the same time."""
    units = sorted(frame["unit"].unique())[:engines]
    frame = frame[frame["unit"].isin(units)]
    offset = {unit: i * start_spread for i, unit in enumerate(units)}
    tick_of = frame["cycle"] + frame["unit"].map(offset)
    for _, rows in frame.assign(tick=tick_of).sort_values(["tick", "unit"]).groupby("tick", sort=True):
        yield [
            {
                "engine": int(row.unit),
                "cycle": int(row.cycle),
                "settings": [float(getattr(row, s)) for s in SETTINGS],
                "sensors": {s: float(getattr(row, s)) for s in SENSORS},
            }
            for row in rows.itertuples(index=False)
        ]


def post(url: str, readings: list[dict], timeout: float = 30) -> dict:
    request = urllib.request.Request(
        f"{url.rstrip('/')}/readings",
        data=json.dumps({"readings": readings}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def replay(
    frame: pd.DataFrame,
    send: Callable[[list[dict]], object],
    *,
    engines: int | None = None,
    start_spread: int = 0,
    delay: float = 0.0,
    limit: int | None = None,
) -> int:
    sent = 0
    for tick, batch in enumerate(batches(frame, engines, start_spread)):
        if limit is not None and tick >= limit:
            break
        send(batch)
        sent += len(batch)
        if delay:
            time.sleep(delay)
    return sent
