"""Idempotent Airflow-to-KFP submission using only small parameters."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from maintenance_prediction.orchestration.ml_pipeline import safe_run_version
from maintenance_prediction.storage.s3 import S3ObjectStore, file_sha256


@dataclass(frozen=True)
class KfpTriggerConfig:
    endpoint: str
    pipeline_package: Path
    experiment_name: str = "maintenance-prediction"
    tuning_enabled: bool = False

    @classmethod
    def from_env(cls) -> "KfpTriggerConfig":
        return cls(
            endpoint=os.getenv("KFP_ENDPOINT", "http://host.docker.internal:8888"),
            pipeline_package=Path(
                os.getenv(
                    "KFP_PIPELINE_PACKAGE",
                    "/opt/airflow/kfp/maintenance-prediction.yaml",
                )
            ),
            experiment_name=os.getenv(
                "KFP_EXPERIMENT_NAME", "maintenance-prediction"
            ),
            tuning_enabled=os.getenv("KFP_TUNING_ENABLED", "false").lower()
            in {"1", "true", "yes"},
        )


def trigger_object_key(dataset_version: str, airflow_run_id: str) -> str:
    return (
        f"kfp-triggers/{dataset_version}/"
        f"{safe_run_version(airflow_run_id)}/trigger.json"
    )


def deterministic_run_name(dataset_version: str, airflow_run_id: str) -> str:
    return f"cmapss-{dataset_version[:12]}-{safe_run_version(airflow_run_id)[:32]}"


def _find_run(client, run_name: str):
    response = client.list_runs(page_size=100, sort_by="created_at desc")
    for run in response.runs or []:
        if str(getattr(run, "display_name", "")) == run_name:
            return run
    return None


def trigger_kfp_pipeline(
    dataset_version: str,
    airflow_run_id: str,
    store: S3ObjectStore,
    config: KfpTriggerConfig | None = None,
    client=None,
) -> dict[str, str]:
    """Submit once for a dataset/Airflow run pair and persist the run identity."""
    config = config or KfpTriggerConfig.from_env()
    if not config.pipeline_package.is_file():
        raise RuntimeError(f"compiled KFP package is missing: {config.pipeline_package}")
    marker_key = trigger_object_key(dataset_version, airflow_run_id)
    existing = store.head(marker_key)
    if existing is not None:
        payload = json.loads(store.read_bytes(marker_key))
        return {**payload, "action": "reused"}

    if client is None:
        try:
            import kfp
        except ImportError as exc:
            raise RuntimeError("KFP SDK is required in the Airflow image") from exc
        client = kfp.Client(host=config.endpoint)

    run_name = deterministic_run_name(dataset_version, airflow_run_id)
    run = _find_run(client, run_name)
    action = "reused"
    if run is None:
        run = client.create_run_from_pipeline_package(
            str(config.pipeline_package),
            arguments={
                "dataset_version": dataset_version,
                "airflow_run_id": airflow_run_id,
                "tuning_enabled": config.tuning_enabled,
            },
            run_name=run_name,
            experiment_name=config.experiment_name,
            enable_caching=False,
        )
        action = "submitted"
    run_id = str(getattr(run, "run_id", None) or getattr(run, "id", ""))
    if not run_id:
        raise RuntimeError("KFP API returned a run without an ID")
    payload = {
        "dataset_version": dataset_version,
        "airflow_run_id": airflow_run_id,
        "kfp_run_id": run_id,
        "kfp_run_name": run_name,
    }
    with tempfile.TemporaryDirectory(prefix="kfp-trigger-") as directory:
        path = Path(directory) / "trigger.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        store.put_file_immutable(path, marker_key, file_sha256(path))
    return {**payload, "action": action}
