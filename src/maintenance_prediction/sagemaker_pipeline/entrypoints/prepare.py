"""Validate and prepare an immutable C-MAPSS dataset inside ProcessingStep."""

from __future__ import annotations

import argparse
from pathlib import Path

from maintenance_prediction.data.pipeline import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("/opt/ml/processing/input/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/ml/processing/output"))
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--prediction-horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _, manifest = prepare_dataset(
        raw_dir=args.input_dir,
        processed_dir=args.output_dir,
        horizon=args.prediction_horizon,
        seed=args.seed,
    )
    if str(manifest["dataset_version"]) != args.dataset_version:
        raise RuntimeError(
            "prepared dataset version does not match the DatasetVersion parameter"
        )


if __name__ == "__main__":
    main()
