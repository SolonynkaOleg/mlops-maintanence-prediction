"""Command-line interface for the maintenance prediction project."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path
from typing import Sequence

from maintenance_prediction.data.pipeline import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_SPLIT_RATIOS,
    prepare_dataset,
)
from maintenance_prediction.training.baseline import (
    DEFAULT_MODEL_VERSION,
    train_baseline,
)
from maintenance_prediction.training.champion_challenger import (
    DEFAULT_CHALLENGER_VERSION,
    DEFAULT_REPORT_PATH,
    compare_models,
    promote_challenger,
    reject_challenger,
    rollback_champion,
    train_challenger,
)


def positive_integer(value: str) -> int:
    """Parse an argparse value that must be a positive integer."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def positive_ratio(value: str) -> float:
    """Parse a split ratio that must be greater than zero."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maintenance-prediction")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare-data", help="download and prepare NASA C-MAPSS FD001 data"
    )
    prepare_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    prepare_parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed")
    )
    prepare_parser.add_argument("--horizon", type=positive_integer, default=30)
    prepare_parser.add_argument(
        "--train-ratio",
        type=positive_ratio,
        default=DEFAULT_SPLIT_RATIOS["train"],
    )
    prepare_parser.add_argument(
        "--validation-ratio",
        type=positive_ratio,
        default=DEFAULT_SPLIT_RATIOS["validation"],
    )
    prepare_parser.add_argument(
        "--test-ratio",
        type=positive_ratio,
        default=DEFAULT_SPLIT_RATIOS["test"],
    )
    prepare_parser.add_argument(
        "--simulation-ratio",
        type=positive_ratio,
        default=DEFAULT_SPLIT_RATIOS["simulation"],
    )
    prepare_parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)

    train_parser = subparsers.add_parser(
        "train-baseline",
        help="train and evaluate the reproducible classification baseline",
    )
    train_parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed")
    )
    train_parser.add_argument(
        "--artifacts-dir", type=Path, default=Path("artifacts/models")
    )
    train_parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    train_parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    train_parser.add_argument(
        "--track-mlflow",
        action="store_true",
        help="log and register this successful training run in MLflow",
    )

    challenger_parser = subparsers.add_parser(
        "train-challenger",
        help="train and register the deterministic Random Forest challenger",
    )
    challenger_parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed")
    )
    challenger_parser.add_argument(
        "--artifacts-dir", type=Path, default=Path("artifacts/models")
    )
    challenger_parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    challenger_parser.add_argument(
        "--model-version", default=DEFAULT_CHALLENGER_VERSION
    )

    compare_parser = subparsers.add_parser(
        "compare-models",
        help="evaluate champion and challenger against the same untouched test set",
    )
    compare_parser.add_argument(
        "--processed-dir", type=Path, default=Path("data/processed")
    )
    compare_parser.add_argument(
        "--report", type=Path, default=DEFAULT_REPORT_PATH
    )
    compare_parser.add_argument(
        "--approved-baseline-version",
        help="version allowed to bootstrap champion when the alias is absent",
    )

    promote_parser = subparsers.add_parser(
        "promote-challenger",
        help="explicitly promote the evaluated challenger when every gate passed",
    )
    promote_parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)

    reject_parser = subparsers.add_parser(
        "reject-challenger",
        help="explicitly reject the evaluated challenger without moving champion",
    )
    reject_parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    reject_parser.add_argument("--reason", required=True)

    rollback_parser = subparsers.add_parser(
        "rollback-champion",
        help="move champion alias to an explicitly selected historical version",
    )
    rollback_parser.add_argument("--version", required=True)

    plan_parser = subparsers.add_parser(
        "maintenance-plan",
        help="generate and return an audited ranked maintenance plan",
    )
    plan_parser.add_argument(
        "--replay-url",
        default=os.getenv("REPLAY_API_URL", "http://localhost:8001"),
    )
    plan_parser.add_argument("--limit", type=positive_integer)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-data":
        prepare_dataset(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            horizon=args.horizon,
            split_ratios={
                "train": args.train_ratio,
                "validation": args.validation_ratio,
                "test": args.test_ratio,
                "simulation": args.simulation_ratio,
            },
            seed=args.seed,
        )
    elif args.command == "train-baseline":
        train_baseline(
            processed_dir=args.processed_dir,
            artifacts_dir=args.artifacts_dir,
            seed=args.seed,
            model_version=args.model_version,
            track_with_mlflow=args.track_mlflow,
        )
    elif args.command == "train-challenger":
        train_challenger(
            processed_dir=args.processed_dir,
            artifacts_dir=args.artifacts_dir,
            seed=args.seed,
            model_version=args.model_version,
        )
    elif args.command == "compare-models":
        compare_models(
            processed_dir=args.processed_dir,
            report_path=args.report,
            approved_baseline_version=args.approved_baseline_version,
        )
    elif args.command == "promote-challenger":
        promote_challenger(report_path=args.report)
    elif args.command == "reject-challenger":
        reject_challenger(args.reason, report_path=args.report)
    elif args.command == "rollback-champion":
        rollback_champion(args.version)
    elif args.command == "maintenance-plan":
        url = f"{args.replay_url.rstrip('/')}/maintenance/plan"
        if args.limit is not None:
            url += f"?limit={args.limit}"
        request = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            plan = json.loads(response.read())
        print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
