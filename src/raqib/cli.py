"""raqib fetch | raqib baseline"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from raqib.baselines import MODELS
from raqib.data import DATASETS, fetch
from raqib.experiment import RunConfig, run, save


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="raqib", description="Remaining useful life for engine fleets.")
    commands = parser.add_subparsers(dest="command", required=True)

    get = commands.add_parser("fetch", help="download C-MAPSS and verify checksums")
    get.add_argument("--data", type=Path, default=Path("data"))

    base = commands.add_parser("baseline", help="train and score a tabular baseline")
    base.add_argument("--data", type=Path, default=Path("data"))
    base.add_argument("--dataset", choices=[*DATASETS, "all"], default="FD001")
    base.add_argument("--model", choices=MODELS, default="gbm")
    base.add_argument("--window", type=int, default=30)
    base.add_argument("--seed", type=int, default=0)
    base.add_argument("--runs", type=Path, default=Path("runs"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        for path in fetch(args.data):
            print(f"ok {path}")
        return 0
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in names:
        config = RunConfig(dataset=name, model=args.model, window=args.window, seed=args.seed)
        record = run(config, args.data)
        path = save(record, args.runs)
        print(json.dumps({"dataset": name, "model": args.model, **record["test"], "saved": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
