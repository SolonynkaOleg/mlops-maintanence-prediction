"""SageMaker scikit-learn inference hooks for the saved pipeline artifact."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


def model_fn(model_dir: str) -> dict[str, object]:
    root = Path(model_dir)
    models = sorted(root.rglob("*.joblib"))
    metadata_files = sorted(root.rglob("*.metadata.json"))
    if len(models) != 1 or len(metadata_files) != 1:
        raise RuntimeError("expected one model and one metadata artifact")
    return {
        "pipeline": joblib.load(models[0]),
        "metadata": json.loads(metadata_files[0].read_text(encoding="utf-8")),
    }


def input_fn(body: str, content_type: str) -> list[dict[str, object]]:
    if content_type != "application/json":
        raise ValueError("only application/json is supported")
    payload = json.loads(body)
    records = payload.get("instances") if isinstance(payload, dict) else payload
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        raise ValueError("request must contain a non-empty instances list")
    return records


def predict_fn(records: list[dict[str, object]], bundle: dict[str, object]) -> list[dict[str, object]]:
    metadata = bundle["metadata"]
    features = list(metadata["feature_list"])
    frame = pd.DataFrame(records)
    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        raise ValueError("missing required features: " + ", ".join(missing))
    probabilities = bundle["pipeline"].predict_proba(frame[features])[:, 1]
    threshold = float(metadata["threshold_selection"]["threshold"])
    return [
        {
            "failure_probability": float(probability),
            "prediction": int(probability >= threshold),
            "threshold": threshold,
            "model_version": str(metadata["model_version"]),
            "prediction_horizon": int(metadata["prediction_horizon"]),
        }
        for probability in probabilities
    ]


def output_fn(predictions: list[dict[str, object]], accept: str) -> tuple[str, str]:
    if accept not in {"application/json", "*/*"}:
        raise ValueError("only application/json is supported")
    return json.dumps({"predictions": predictions}), "application/json"
