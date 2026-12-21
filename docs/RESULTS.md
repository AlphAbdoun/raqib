# Results

Test RUL is capped at 125 cycles, as in training. Each engine is scored once, on its last recorded window. Window length 30, seed 0, CPU only. Intervals target 80 % coverage.

## Day 1: tabular baselines

Interval calibrated with one conformal correction on held-out training engines.

| Set | Conditions | Faults | Model | RMSE | MAE | NASA score | Coverage | Width |
|---|---|---|---|---|---|---|---|---|
| FD001 | 1 | 1 | Ridge | 15.23 | 12.30 | 399 | | |
| FD001 | 1 | 1 | Gradient boosting | 13.25 | 9.90 | 262 | 0.83 | 33.0 |
| FD002 | 6 | 1 | Ridge | 16.11 | 12.78 | 1206 | | |
| FD002 | 6 | 1 | Gradient boosting | 13.78 | 9.78 | 937 | 0.84 | 36.2 |
| FD003 | 1 | 2 | Ridge | 16.34 | 13.39 | 510 | | |
| FD003 | 1 | 2 | Gradient boosting | 13.17 | 8.92 | 339 | 0.71 | 26.7 |
| FD004 | 6 | 2 | Ridge | 18.78 | 14.91 | 1716 | | |
| FD004 | 6 | 2 | Gradient boosting | 14.04 | 9.63 | 945 | 0.74 | 31.4 |

Normalising per operating condition is what keeps FD002 and FD004 close to the single-condition sets. Coverage falls short on the two-fault sets, which day 2 fixes.

Reproduce:

```bash
raqib fetch --data data
raqib train --data data --dataset all --model gbm
```

## Day 2: sequence models and per-band calibration

30 % of the training engines are held out and split three ways: one third stops training early, one third calibrates the interval, one third checks it. Sequence models see sensors smoothed with a causal exponential filter (alpha 0.3) and average five seeds.

| Set | Model | RMSE | MAE | NASA score | Coverage | Width | Train time |
|---|---|---|---|---|---|---|---|
| FD001 | Gradient boosting | 13.61 | 10.00 | 276 | 0.82 | 33.8 | 7 s |
| FD001 | 1D CNN, 5 seeds | 15.78 | 11.78 | 507 | 0.87 | 38.3 | 86 s |
| FD001 | LSTM, 5 seeds | 15.88 | 11.58 | 619 | 0.85 | 37.1 | 116 s |
| FD002 | Gradient boosting | 13.82 | 9.90 | 1008 | 0.86 | 35.9 | 11 s |
| FD002 | 1D CNN, 5 seeds | 15.65 | 12.04 | 1050 | 0.85 | 37.6 | 163 s |
| FD002 | LSTM, 5 seeds | 14.64 | 10.94 | 969 | 0.79 | 29.4 | 410 s |
| FD003 | Gradient boosting | 13.59 | 9.57 | 334 | 0.83 | 32.0 | 8 s |
| FD003 | 1D CNN, 5 seeds | 16.30 | 12.29 | 894 | 0.77 | 32.8 | 143 s |
| FD003 | LSTM, 5 seeds | 15.15 | 10.71 | 799 | 0.73 | 22.8 | 259 s |
| FD004 | Gradient boosting | 14.26 | 9.66 | 990 | 0.82 | 35.1 | 10 s |
| FD004 | 1D CNN, 5 seeds | 17.10 | 12.73 | 1477 | 0.84 | 38.3 | 271 s |
| FD004 | LSTM, 5 seeds | 14.82 | 10.52 | 1079 | 0.79 | 30.4 | 545 s |

What changed and what it shows:

- **Calibration per band of predicted RUL.** One global correction is dominated by healthy engines, whose capped target is easy to cover, so engines close to failure were under-covered (0.71 on FD003, 0.74 on FD004). Calibrating each band (below 40, 40 to 80, above 80 cycles) separately brings gradient boosting to 0.82 to 0.86 on all four sets, at a cost of a few cycles of width.
- **Gradient boosting on window features stays the most accurate model here.** Its features (level, spread, slope and change over the window) already do the denoising that the sequence models have to learn from about 70 to 180 training engines per set. The LSTM comes closest on the six-condition sets.
- **Five-seed averaging** lowers single-run variance: on FD001 individual CNN runs ranged from 15.6 to 18.8 RMSE.
- Day 3 serves the boosting model by default; the sequence models stay available behind the same interface.

Reproduce:

```bash
raqib train --data data --dataset all --model gbm --save-model models
raqib train --data data --dataset all --model lstm --members 5 --save-model models
```

## Day 3: alerts in the live service

The check engines (held out from training, calibration and early stopping, and run to failure) were replayed cycle by cycle through the service with the gradient boosting model. An alert's lead time is how many cycles before the last recorded cycle it first fired. Thresholds: warning at 30 predicted cycles, critical at 15, anomaly after 3 cycles above the healthy limit.

| Set | Engines | RUL warning: engines, median lead, earliest-to-fail lead | RUL critical: median, min | Anomaly: engines, median lead |
|---|---|---|---|---|
| FD001 | 10 | 10 of 10, 30, 23 | 17, 13 | 10 of 10, 27.5 |
| FD002 | 26 | 26 of 26, 28, 18 | 14.5, 9 | 21 of 26, 22 |
| FD003 | 10 | 10 of 10, 29, 17 | 14.5, 5 | 10 of 10, 38 |
| FD004 | 25 | 25 of 25, 29, 15 | 14, 7 | 21 of 25, 27 |

Every check engine received a maintenance warning before failing. The anomaly score, which knows nothing about RUL, independently flags most engines about a month of cycles ahead; on a few engines it fired in the last cycles only, which is why it complements rather than replaces the RUL alert.

Throughput on a laptop-class CPU: 20 engines replayed with one request per fleet tick, about 320 readings a second including a fresh RUL, interval and health score per engine per tick.
