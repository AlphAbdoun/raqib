# Plan

Raqib estimates the remaining useful life (RUL) of turbofan engines from their sensor history and flags abnormal behaviour. It is built in four steps.

## Day 1: data and baselines
- Loader for the NASA C-MAPSS sets FD001 to FD004 with checksum verification.
- Training target: remaining cycles, capped at 125 because early-life degradation is not observable.
- Preprocessing fitted on training data only: drop flat sensors, find operating conditions, normalise each sensor per condition.
- Sliding windows per engine, tabular features per window (level, spread, trend).
- Baselines: ridge regression and gradient boosting, with quantile models for an interval.
- Metrics: RMSE, MAE, NASA asymmetric score, interval coverage. Validation split by engine, never by row.

## Day 2: deep models
- 1D-CNN and LSTM in PyTorch on raw windows, quantile heads for intervals, averaged over seeds.
- Interval calibration per band of predicted RUL.
- Training CLI with early stopping, seeded runs and a JSON record per run.
- Results table across the four sets.

## Day 3: service
- FastAPI service that receives sensor readings per engine, keeps each engine's recent window and returns RUL with an interval.
- Anomaly score from PCA monitoring (T2 and SPE) fitted on healthy cycles, PSI drift check against training statistics, alerts with lead times measured on held-out engines.

## Day 4: dashboard and packaging
- React and TypeScript fleet view: engines ranked by risk, RUL trend with interval, sensor charts, alerts, drift.
- Docker Compose stack that fetches the data, trains, serves, replays a fleet and serves the dashboard.
- CI for the Python package, the dashboard and the images. README with results.
