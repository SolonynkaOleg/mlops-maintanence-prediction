"""Retry-safe application helpers for the end-to-end Airflow ML pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
from mlflow import MlflowClient

from maintenance_prediction.orchestration.ingestion import (
    IngestionConfig,
    PROCESSED_FILES,
)
from maintenance_prediction.storage.s3 import (
    S3ObjectStore,
    file_sha256,
    pipeline_summary_object_key,
    processed_object_key,
)
from maintenance_prediction.tracking.mlflow_tracking import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    MLflowTrackingConfig,
    get_model_version_by_alias_or_none,
    load_registered_model_context,
)
from maintenance_prediction.training.champion_challenger import (
    PromotionRules,
    compare_models,
    promote_challenger,
    reject_challenger,
    select_challenger_parameters,
    train_challenger,
)


def safe_run_version(run_id: str) -> str:
    readable = "".join(character if character.isalnum() else "-" for character in run_id)
    readable = "-".join(part for part in readable.split("-") if part)[:48]
    digest = hashlib.sha256(run_id.encode()).hexdigest()[:12]
    return f"{readable or 'run'}-{digest}"


def materialize_processed_artifacts(
    dataset_version: str, config: IngestionConfig, store: S3ObjectStore
) -> dict[str, object]:
    """Materialize verified S3 artifacts for application training functions."""
    destination = config.work_dir / "processed" / dataset_version
    destination.mkdir(parents=True, exist_ok=True)
    objects: list[dict[str, object]] = []
    for filename in PROCESSED_FILES:
        key = processed_object_key(dataset_version, filename)
        head = store.head(key)
        if head is None:
            raise RuntimeError(f"required processed object is missing: {key}")
        expected = str(head.get("Metadata", {}).get("sha256", ""))
        target = destination / filename
        action = "reused"
        if not target.is_file() or not expected or file_sha256(target) != expected:
            payload = store.read_bytes(key)
            with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temporary:
                temporary.write(payload)
                temporary_path = Path(temporary.name)
            os.replace(temporary_path, target)
            action = "downloaded"
        if expected and file_sha256(target) != expected:
            raise RuntimeError(f"materialized checksum mismatch: {key}")
        objects.append({"key": key, "sha256": expected, "action": action})
    return {
        "dataset_version": dataset_version,
        "processed_dir": str(destination),
        "objects": objects,
    }


def run_parameter_selection(processed_dir: Path) -> dict[str, object]:
    return select_challenger_parameters(Path(processed_dir))


def train_challenger_idempotent(
    processed_dir: Path,
    artifacts_dir: Path,
    dataset_version: str,
    airflow_run_id: str,
    parameters: dict[str, int],
    tracking_config: MLflowTrackingConfig | None = None,
) -> dict[str, str]:
    config = tracking_config or MLflowTrackingConfig.from_env()
    run_key = f"{airflow_run_id}:{dataset_version}"
    client = MlflowClient(tracking_uri=config.tracking_uri)
    versions = client.search_model_versions(f"name = '{config.registered_model_name}'")
    existing = next(
        (version for version in versions if version.tags.get("pipeline_run_key") == run_key),
        None,
    )
    if existing is not None:
        load_registered_model_context(config, version=str(existing.version))
        client.set_registered_model_alias(
            config.registered_model_name, CHALLENGER_ALIAS, existing.version
        )
        return {
            "run_id": str(existing.run_id),
            "registered_model_name": config.registered_model_name,
            "registered_model_version": str(existing.version),
            "model_alias": CHALLENGER_ALIAS,
            "action": "reused",
        }

    model_version = f"airflow-{hashlib.sha256(run_key.encode()).hexdigest()[:12]}"
    _, metadata, tracking = train_challenger(
        processed_dir=Path(processed_dir),
        artifacts_dir=Path(artifacts_dir),
        seed=int(os.getenv("CMAPSS_RANDOM_SEED", "42")),
        model_version=model_version,
        tracking_config=config,
        model_parameters=parameters,
        run_tags={
            "airflow_run_id": airflow_run_id,
            "pipeline_run_key": run_key,
        },
    )
    if str(metadata["dataset_version"]) != dataset_version:
        raise RuntimeError("trained challenger dataset version mismatch")
    return {**tracking, "action": "trained"}


def compare_models_idempotent(
    processed_dir: Path,
    report_path: Path,
    challenger_version: str,
    tracking_config: MLflowTrackingConfig | None = None,
) -> dict[str, object]:
    report_path = Path(report_path)
    if report_path.is_file():
        cached = json.loads(report_path.read_text(encoding="utf-8"))
        if str(cached.get("challenger", {}).get("version")) == challenger_version:
            return cached
    return compare_models(
        Path(processed_dir),
        tracking_config=tracking_config or MLflowTrackingConfig.from_env(),
        rules=PromotionRules.from_env(),
        report_path=report_path,
    )


def apply_promotion_decision(
    report_path: Path, tracking_config: MLflowTrackingConfig | None = None
) -> dict[str, str]:
    config = tracking_config or MLflowTrackingConfig.from_env()
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    challenger_version = str(report["challenger"]["version"])
    client = MlflowClient(tracking_uri=config.tracking_uri)
    champion = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHAMPION_ALIAS
    )
    if report["approved_for_promotion"]:
        if champion is not None and str(champion.version) == challenger_version:
            return {"decision": "promoted", "champion_version": challenger_version}
        promoted = promote_challenger(Path(report_path), config)
        return {"decision": "promoted", "champion_version": promoted}

    challenger = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHALLENGER_ALIAS
    )
    if challenger is not None and str(challenger.version) == challenger_version:
        reject_challenger("automated promotion gates rejected challenger", Path(report_path), config)
    champion = client.get_model_version_by_alias(
        config.registered_model_name, CHAMPION_ALIAS
    )
    return {"decision": "rejected", "champion_version": str(champion.version)}


def _read_json(url: str) -> dict[str, object]:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def verify_serving_champion(
    expected_version: str,
    api_url: str,
    timeout_seconds: float = 120,
    poll_seconds: float = 2,
) -> dict[str, str]:
    deadline = time.monotonic() + timeout_seconds
    last_version = "unavailable"
    while time.monotonic() < deadline:
        try:
            info = _read_json(f"{api_url.rstrip('/')}/model-info")
            last_version = str(info.get("mlflow_model_version"))
            if last_version == str(expected_version):
                return {
                    "mlflow_model_version": last_version,
                    "mlflow_run_id": str(info.get("mlflow_run_id")),
                }
        except Exception:
            pass
        time.sleep(poll_seconds)
    raise RuntimeError(
        f"serving API did not refresh to champion {expected_version}; observed {last_version}"
    )


def run_inference_smoke_test(processed_dir: Path, api_url: str) -> dict[str, object]:
    info = _read_json(f"{api_url.rstrip('/')}/model-info")
    features = list(info["expected_features"])
    frame = pd.read_parquet(Path(processed_dir) / "test.parquet", columns=features)
    row = frame.iloc[0]
    payload = {}
    for feature in features:
        value = row[feature]
        payload[feature] = None if pd.isna(value) else value.item() if hasattr(value, "item") else value
    request = urllib.request.Request(
        f"{api_url.rstrip('/')}/predict",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        prediction = json.loads(response.read())["predictions"][0]
    return {
        "status": "passed",
        "mlflow_model_version": prediction["mlflow_model_version"],
        "mlflow_run_id": prediction["mlflow_run_id"],
        "prediction": prediction["prediction"],
        "failure_probability": prediction["failure_probability"],
    }


def save_pipeline_summary(
    summary: dict[str, object], store: S3ObjectStore
) -> dict[str, object]:
    dataset_version = str(summary["dataset_version"])
    run_version = safe_run_version(str(summary["airflow_run_id"]))
    key = pipeline_summary_object_key(dataset_version, run_version)
    if store.head(key) is not None:
        existing = json.loads(store.read_bytes(key))
        return {"key": key, "action": "reused", "summary": existing}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "summary.json"
        path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        action = store.put_file_immutable(path, key)
        checksum = file_sha256(path)
    return {"key": key, "sha256": checksum, "action": action, "summary": summary}
