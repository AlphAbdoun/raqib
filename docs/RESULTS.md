# Results

Test RUL is capped at 125 cycles, as in training. Each engine is scored once, on its last recorded window. Window length 30, seed 0. Intervals target 80 % coverage; the gradient boosting interval is conformally calibrated on held-out training engines.

## Day 1: tabular baselines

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

Normalising per operating condition is what keeps FD002 and FD004 close to the single-condition sets. Coverage falls short on the two-fault sets: their test engines are cut at points that the calibration engines represent less well, which day 2 revisits.

Reproduce:

```bash
raqib fetch --data data
raqib baseline --data data --dataset all --model gbm
```
