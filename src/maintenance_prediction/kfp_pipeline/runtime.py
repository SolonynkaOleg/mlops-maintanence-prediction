"""Thin KFP task adapters around the existing application services."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from mlflow import MlflowClient

from maintenance_prediction.data.cmapss import REQUIRED_FILES
from maintenance_prediction.orchestration.ingestion import (
    IngestionConfig,
    prepare_versioned_dataset,
    storage_from_env,
    upload_processed_artifacts,
)
from maintenance_prediction.orchestration.ml_pipeline import (
    apply_promotion_decision,
    compare_models_idempotent,
    materialize_processed_artifacts,
    run_inference_smoke_test,
    run_parameter_selection,
    safe_run_version,
    save_pipeline_summary,
    train_challenger_idempotent,
    verify_serving_champion,
)
from maintenance_prediction.storage.s3 import (
    file_sha256,
    processed_object_key,
    raw_object_key,
)
from maintenance_prediction.tracking.mlflow_tracking import (
    CHAMPION_ALIAS,
    MLflowTrackingConfig,
    get_model_version_by_alias_or_none,
)
from maintenance_prediction.training.baseline import train_baseline


def _s3_uri(key: str) -> str:
    store = storage_from_env()
    return f"s3://{store.settings.bucket}/{key}"


def resolve_dataset(dataset_version: str) -> dict[str, str]:
    """Validate the immutable Airflow-produced raw dataset in object storage."""
    store = storage_from_env()
    verified = []
    for filename in REQUIRED_FILES:
        key = raw_object_key(dataset_version, filename)
        metadata = store.head(key)
        if metadata is None:
            raise RuntimeError(f"Airflow raw object is missing: {key}")
        checksum = str(metadata.get("Metadata", {}).get("sha256", ""))
        if not checksum:
            raise RuntimeError(f"Airflow raw object has no checksum: {key}")
        verified.append(store.validate(key, checksum))
    return {
        "dataset_version": dataset_version,
        "raw_uri": _s3_uri(f"raw/{dataset_version}"),
        "verified_objects_json": json.dumps(verified, sort_keys=True),
    }


def process_dataset(dataset_version: str) -> dict[str, str]:
    """Download raw objects, call existing preparation, and upload immutable splits."""
    store = storage_from_env()
    with tempfile.TemporaryDirectory(prefix="kfp-process-") as directory:
        work_dir = Path(directory)
        raw_dir = work_dir / "raw"
        raw_dir.mkdir(parents=True)
        for filename in REQUIRED_FILES:
            (raw_dir / filename).write_bytes(
                store.read_bytes(raw_object_key(dataset_version, filename))
            )
        config = IngestionConfig(
            work_dir=work_dir,
            horizon=IngestionConfig.from_env().horizon,
            split_ratios=IngestionConfig.from_env().split_ratios,
            seed=IngestionConfig.from_env().seed,
        )
        prepared = prepare_versioned_dataset(
            {"dataset_version": dataset_version, "raw_dir": str(raw_dir)}, config
        )
        uploaded = upload_processed_artifacts(prepared, store)
    manifest_key = processed_object_key(dataset_version, "manifest.json")
    manifest = json.loads(store.read_bytes(manifest_key))
    if str(manifest.get("dataset_version")) != dataset_version:
        raise RuntimeError("processed manifest dataset version mismatch")
    return {
        "processed_uri": _s3_uri(f"processed/{dataset_version}"),
        "objects_json": json.dumps(uploaded["objects"], sort_keys=True),
    }


def tune_parameters(dataset_version: str, enabled: bool) -> str:
    from maintenance_prediction.training.champion_challenger import (
        select_challenger_parameters,
    )

    store = storage_from_env()
    with tempfile.TemporaryDirectory(prefix="kfp-tune-") as directory:
        config = IngestionConfig(work_dir=Path(directory))
        materialized = materialize_processed_artifacts(dataset_version, config, store)
        result = select_challenger_parameters(
            Path(str(materialized["processed_dir"])), enabled=enabled
        )
    return json.dumps(result, sort_keys=True)


def _ensure_baseline_champion(processed_dir: Path, artifacts_dir: Path) -> str:
    config = MLflowTrackingConfig.from_env()
    client = MlflowClient(tracking_uri=config.tracking_uri)
    champion = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHAMPION_ALIAS
    )
    if champion is not None:
        return str(champion.version)
    manifest = json.loads((processed_dir / "manifest.json").read_text(encoding="utf-8"))
    dataset_version = str(manifest["dataset_version"])
    candidates = client.search_model_versions(f"name = '{config.registered_model_name}'")
    matching = [
        item
        for item in candidates
        if item.tags.get("model_family") in {"baseline", "logistic_regression"}
        and item.tags.get("dataset_version") == dataset_version
        and item.tags.get("validation_status") == "passed"
    ]
    if matching:
        selected = max(matching, key=lambda item: int(item.version))
        client.set_registered_model_alias(
            config.registered_model_name, CHAMPION_ALIAS, selected.version
        )
        return str(selected.version)
    train_baseline(
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir / "baseline",
        seed=IngestionConfig.from_env().seed,
        model_version=f"kfp-baseline-{dataset_version[:12]}",
        track_with_mlflow=True,
    )
    champion = client.get_model_version_by_alias(
        config.registered_model_name, CHAMPION_ALIAS
    )
    return str(champion.version)


def train_candidate(
    dataset_version: str, run_key: str, parameters_json: str
) -> dict[str, str]:
    parameters = json.loads(parameters_json)["parameters"]
    if not isinstance(parameters, dict):
        raise RuntimeError("selected model parameters are invalid")
    store = storage_from_env()
    with tempfile.TemporaryDirectory(prefix="kfp-train-") as directory:
        root = Path(directory)
        materialized = materialize_processed_artifacts(
            dataset_version, IngestionConfig(work_dir=root), store
        )
        processed_dir = Path(str(materialized["processed_dir"]))
        _ensure_baseline_champion(processed_dir, root / "models")
        return train_challenger_idempotent(
            processed_dir,
            root / "models" / safe_run_version(run_key),
            dataset_version,
            f"kfp:{run_key}",
            {str(key): int(value) for key, value in parameters.items()},
        )


def evaluate_candidate(
    dataset_version: str, run_key: str, challenger_version: str
) -> dict[str, str]:
    store = storage_from_env()
    with tempfile.TemporaryDirectory(prefix="kfp-evaluate-") as directory:
        root = Path(directory)
        materialized = materialize_processed_artifacts(
            dataset_version, IngestionConfig(work_dir=root), store
        )
        report_path = root / "evaluation.json"
        report = compare_models_idempotent(
            Path(str(materialized["processed_dir"])), report_path, challenger_version
        )
        key = (
            f"pipeline-runs/{dataset_version}/{safe_run_version(run_key)}/"
            "evaluation.json"
        )
        store.put_file_immutable(report_path, key, file_sha256(report_path))
    return {
        "report_uri": _s3_uri(key),
        "approved": str(bool(report["approved_for_promotion"])).lower(),
        "evaluation_run_id": str(report["evaluation_run_id"]),
        "metrics_json": json.dumps(
            {
                "champion": report["champion"],
                "challenger": report["challenger"],
                "gates": report["gates"],
            },
            sort_keys=True,
        ),
    }


def _key_from_uri(uri: str) -> str:
    store = storage_from_env()
    prefix = f"s3://{store.settings.bucket}/"
    if not uri.startswith(prefix):
        raise RuntimeError("artifact URI is outside the configured bucket")
    return uri[len(prefix) :]


def apply_decision(report_uri: str) -> dict[str, str]:
    store = storage_from_env()
    with tempfile.TemporaryDirectory(prefix="kfp-promote-") as directory:
        report_path = Path(directory) / "evaluation.json"
        report_path.write_bytes(store.read_bytes(_key_from_uri(report_uri)))
        return apply_promotion_decision(report_path)


def verify_serving(expected_version: str) -> dict[str, str]:
    import os

    return verify_serving_champion(
        expected_version,
        os.environ["PREDICTION_API_URL"],
        float(os.getenv("SERVING_REFRESH_TIMEOUT_SECONDS", "120")),
    )


def smoke_test(dataset_version: str) -> dict[str, object]:
    import os

    store = storage_from_env()
    with tempfile.TemporaryDirectory(prefix="kfp-smoke-") as directory:
        materialized = materialize_processed_artifacts(
            dataset_version, IngestionConfig(work_dir=Path(directory)), store
        )
        return run_inference_smoke_test(
            Path(str(materialized["processed_dir"])), os.environ["PREDICTION_API_URL"]
        )


def finalize_summary(
    *,
    dataset_version: str,
    airflow_run_id: str,
    kfp_run_id: str,
    mlflow_run_id: str,
    registered_model_version: str,
    evaluation_run_id: str,
    metrics_json: str,
    decision: str,
    champion_version: str,
    serving_run_id: str,
    smoke_json: str,
) -> dict[str, object]:
    summary = {
        "summary_version": 2,
        "orchestrator": "kubeflow-pipelines",
        "dataset_version": dataset_version,
        "airflow_run_id": airflow_run_id,
        "kfp_run_id": kfp_run_id,
        "mlflow_run_id": mlflow_run_id,
        "registered_model_version": registered_model_version,
        "evaluation_run_id": evaluation_run_id,
        "evaluation": json.loads(metrics_json),
        "promotion_decision": decision,
        "final_champion_version": champion_version,
        "serving_run_id": serving_run_id,
        "inference_smoke_test": json.loads(smoke_json),
        "stages": {
            "dataset_resolution": "passed",
            "processing": "passed",
            "training": "passed",
            "evaluation": "passed",
            "promotion": decision,
            "serving_verification": "passed",
            "inference_smoke_test": "passed",
        },
    }
    return save_pipeline_summary(summary, storage_from_env())
