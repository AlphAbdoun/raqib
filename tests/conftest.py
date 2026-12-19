from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from raqib.data import COLUMNS, SENSORS


def synthetic_fleet(
    units: int = 12, conditions: int = 1, seed: int = 0, min_life: int = 120, max_life: int = 260
) -> pd.DataFrame:
    """Engines that degrade until failure: a few sensors drift with wear, the rest are noise or flat,
    and each cycle runs in one of a few operating conditions that shift every sensor."""
    rng = np.random.default_rng(seed)
    regimes = rng.normal(0, 1, (conditions, 3)) * [10, 0.3, 20] + [20, 0.5, 80]
    offsets = rng.normal(0, 5, (conditions, len(SENSORS)))
    rows = []
    for unit in range(1, units + 1):
        life = int(rng.integers(min_life, max_life))
        wear_rate = rng.uniform(0.8, 1.2)
        for cycle in range(1, life + 1):
            k = int(rng.integers(conditions))
            wear = np.exp((cycle / life) * 3 * wear_rate) - 1
            sensors = rng.normal(0, 0.3, len(SENSORS)) + 50 + offsets[k]
            sensors[[1, 2, 6, 10]] += wear * np.array([1.0, 1.5, -0.8, 1.2])
            sensors[[0, 4, 15]] = 100.0 + offsets[k, [0, 4, 15]]
            rows.append([unit, cycle, *regimes[k], *sensors])
    frame = pd.DataFrame(rows, columns=COLUMNS)
    return frame.astype({"unit": "int32", "cycle": "int32"})


@pytest.fixture
def fleet() -> pd.DataFrame:
    return synthetic_fleet()
