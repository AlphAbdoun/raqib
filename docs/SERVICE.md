# Service

`raqib serve --model models/FD001_gbm` loads a folder written by `raqib train --save-model` and starts the HTTP service. Interactive documentation is at `/docs`.

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Model, data set, window length, interval level, engines tracked. |
| POST | `/readings` | A batch of readings: `engine`, `cycle`, `settings` (3 values), `sensors` (`s1` to `s21`). Returns the new assessment of every engine in the batch. A repeated cycle is ignored, an older one is refused with 409. |
| GET | `/engines` | Every engine with its latest RUL, interval and anomaly score, closest to failure first. |
| GET | `/engines/{id}` | RUL trend, recent sensor values (normalised sensors only), and the engine's alerts. |
| DELETE | `/engines/{id}` | Forget an engine after maintenance and clear its alerts. |
| GET | `/alerts` | Active alerts, critical first; `?active=false` for the history. |
| POST | `/alerts/{id}/ack` | Mark an alert as seen. |
| GET | `/drift` | Population stability index per sensor over the latest readings, and the sensors above 0.2. |

How an assessment is made:

1. The engine's recent cycles go through the preprocessing fitted at training time: flat sensors dropped, operating condition assigned, each sensor standardised within its condition.
2. The last window goes to the model, which returns a point estimate and a conformally calibrated 80 % interval.
3. The latest cycle is scored against healthy behaviour (PCA, T2 and SPE, 1.0 is the 99th percentile of healthy cycles).
4. Alert rules run on the result: maintenance warning and critical levels on RUL, and an anomaly alert after several cycles above the healthy limit.

Drift compares the fleet's recent readings to the training distribution. A worn fleet drifts by nature, so a drift flag asks whether the model still matches the fleet, not whether an engine is failing.

Stream a recorded fleet into a running service:

```bash
raqib replay --data data --dataset FD001 --part train --engines 20 --spread 8 --delay 0.2
```

State is kept in memory, so a restart starts the fleet over.
