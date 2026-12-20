# Raqib

Remaining useful life estimation and early warning for engine fleets, trained on the NASA C-MAPSS turbofan degradation data.

Work in progress, built in four steps: see [docs/PLAN.md](docs/PLAN.md). Current results are in [docs/RESULTS.md](docs/RESULTS.md).

```bash
pip install -e ".[dev,deep]"
raqib fetch --data data
raqib train --data data --dataset all --model gbm --save-model models
raqib train --data data --dataset FD004 --model lstm --members 5
pytest
```

The C-MAPSS data comes from the NASA Prognostics Center of Excellence (A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008). `raqib fetch` checks every file against its published SHA-256 before use.

## License

MIT
