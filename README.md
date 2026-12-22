# Raqib

Predictive maintenance for engine fleets. Raqib learns from run-to-failure sensor histories how many cycles an engine has left, gives a calibrated range around that estimate, flags sensor patterns that leave healthy behaviour, and warns when incoming data no longer matches what the model was trained on. It ships as a Python library, an HTTP service and a fleet dashboard.

![Fleet dashboard: engines ranked by remaining life with 80 % ranges, the selected engine's RUL trend and its sensors](docs/screenshots/fleet.png)

## Results on NASA C-MAPSS

Each test engine is scored once, on its last recorded window, against its true RUL capped at 125 cycles.

| Set | Operating conditions | Fault modes | RMSE | NASA score | 80 % range coverage |
|---|---|---|---|---|---|
| FD001 | 1 | 1 | 13.61 | 276 | 0.82 |
| FD002 | 6 | 1 | 13.82 | 1008 | 0.86 |
| FD003 | 1 | 2 | 13.59 | 334 | 0.83 |
| FD004 | 6 | 2 | 14.26 | 990 | 0.82 |

On engines held out from training and run to failure through the live service, every engine received a maintenance warning before failing, with a median of 28 to 30 cycles of notice. The full comparison with ridge, 1D CNN and LSTM models, and the alert lead times, are in [docs/RESULTS.md](docs/RESULTS.md).

## How it works

1. **Preprocessing fitted on training engines only.** Flat sensors are dropped, each cycle is assigned to one of the operating conditions found by clustering the three settings, and every sensor is standardised within its condition. In FD002 and FD004 the flight condition moves the sensors far more than wear does, so this step is what makes the six-condition sets as tractable as the others.
2. **Windows and features.** The last 30 cycles of an engine form a window; tabular models see each sensor's level, spread, slope and change over the window, sequence models see the window itself.
3. **Models.** Gradient boosting with two quantile models for the interval (default), ridge regression, and a 1D CNN and an LSTM with quantile heads averaged over five seeds. Validation always splits by engine, never by row.
4. **Calibrated intervals.** Conformalised quantile regression on held-out engines, done separately for engines near failure, mid-life and healthy, because one global correction is dominated by healthy engines and leaves the ones that matter under-covered.
5. **Health score.** PCA monitoring fitted on early-life cycles: T2 measures movement inside the healthy subspace, SPE movement out of it, both scaled so 1.0 is the 99th percentile of healthy behaviour.
6. **Drift.** Population stability index of recent readings against the training distribution, per sensor.
7. **Service.** FastAPI keeps each engine's recent cycles, reassesses it on every reading and raises maintenance and anomaly alerts. See [docs/SERVICE.md](docs/SERVICE.md).

## Run it

With Docker:

```bash
docker compose up --build
```

This downloads C-MAPSS and checks its checksums, trains the FD001 model, starts the service on port 8000, streams 24 recorded engines into it and serves the dashboard on http://localhost:8080.

Without Docker:

```bash
pip install -e ".[dev,serve]"
raqib fetch --data data
raqib train --data data --dataset FD001 --model gbm --save-model models
raqib serve --model models/FD001_gbm
raqib replay --data data --dataset FD001 --part train      # in another terminal

cd dashboard && npm install && npm run dev                 # http://localhost:5173
```

Sequence models need `pip install -e ".[deep]"`, then for example `raqib train --dataset FD004 --model lstm --members 5`.

## Tests

```bash
pytest                      # 52 tests: data, preprocessing, models, calibration, health, service
cd dashboard && npm test    # chart and risk helpers
```

## Project layout

```
src/raqib/      data, preprocessing, windows, models, calibration, health, fleet state, API, CLI
dashboard/      React and TypeScript fleet dashboard
docker/         images for the service and the dashboard
docs/           plan, results, service reference
```

## Data

The C-MAPSS data comes from the NASA Prognostics Center of Excellence (A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008). `raqib fetch` checks every file against its published SHA-256 before use.

## License

MIT
