"""Invoke the deployed endpoint with one leakage-free test record."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import boto3

from maintenance_prediction.training.baseline import load_training_splits, select_feature_columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-name", required=True)
    parser.add_argument("--dataset-dir", type=Path, default=Path("/opt/ml/processing/input/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/ml/processing/smoke"))
    args = parser.parse_args()

    splits, _ = load_training_splits(args.dataset_dir)
    features = select_feature_columns(splits["test"])
    record = splits["test"].iloc[0][features].to_dict()
    response = boto3.client("sagemaker-runtime").invoke_endpoint(
        EndpointName=args.endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps({"instances": [record]}).encode(),
    )
    payload = json.loads(response["Body"].read())
    predictions = payload.get("predictions", [])
    if len(predictions) != 1 or not 0 <= float(predictions[0]["failure_probability"]) <= 1:
        raise RuntimeError("endpoint returned an invalid prediction response")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "smoke-test.json").write_text(
        json.dumps({"status": "passed", "response": payload}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
