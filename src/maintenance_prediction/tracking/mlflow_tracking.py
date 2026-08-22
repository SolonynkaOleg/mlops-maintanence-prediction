"""MLflow tracking and registry helpers for training and model governance."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

DEFAULT_EXPERIMENT_NAME = "failure-prediction"
DEFAULT_REGISTERED_MODEL_NAME = "maintenance-failure-baseline"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"


@dataclass(frozen=True)
class MLflowTrackingConfig:
    """Environment-backed MLflow client configuration."""

    tracking_uri: str
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    registered_model_name: str = DEFAULT_REGISTERED_MODEL_NAME
    artifact_location: str | None = None

    @classmethod
    def from_env(cls) -> "MLflowTrackingConfig":
        return cls(
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
            experiment_name=os.getenv(
                "MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME
            ),
            registered_model_name=os.getenv(
                "MLFLOW_REGISTERED_MODEL_NAME", DEFAULT_REGISTERED_MODEL_NAME
            ),
            artifact_location=os.getenv("MLFLOW_EXPERIMENT_ARTIFACT_LOCATION") or None,
        )


@dataclass(frozen=True)
class RegisteredModelContext:
    """A frozen registry version plus the serving metadata stored on its run."""

    model: object
    model_name: str
    version: str
    run_id: str
    threshold: float
    dataset_version: str
    prediction_horizon: int
    features: tuple[str, ...]
    model_version: str


def git_commit() -> str | None:
    """Return the current Git commit when training runs inside a worktree."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if len(commit) == 40 else None


def get_or_create_experiment(
    client: MlflowClient, config: MLflowTrackingConfig
) -> str:
    existing = client.get_experiment_by_name(config.experiment_name)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(
        config.experiment_name, artifact_location=config.artifact_location
    )


def flatten_scalars(payload: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_scalars(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened[name] = float(value)
    return flattened


def _flatten_parameters(payload: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flattened: dict[str, str] = {}
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_parameters(value, name))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            flattened[name] = str(value)
    return flattened


def get_model_version_by_alias_or_none(
    client: MlflowClient, model_name: str, alias: str
):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None


def track_training_run(
    *,
    config: MLflowTrackingConfig,
    model: Pipeline,
    metadata: dict[str, object],
    source_manifest_path: Path,
    local_model_path: Path,
    local_metadata_path: Path,
    input_example: pd.DataFrame,
    model_family: str,
    alias: str | None,
    extra_tags: dict[str, str] | None = None,
) -> dict[str, str]:
    """Log one fitted pipeline and register it under the stable model name."""
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    mlflow.set_tracking_uri(config.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    experiment_id = get_or_create_experiment(client, config)
    model_version = str(metadata["model_version"])
    dataset_version = str(metadata["dataset_version"])
    threshold = float(metadata["threshold_selection"]["threshold"])  # type: ignore[index]
    parameters = _flatten_parameters(metadata["parameters"])  # type: ignore[arg-type]
    parameters.update(
        {
            "model_version": model_version,
            "dataset_version": dataset_version,
            "source_checksum": str(metadata["source_checksum"]),
            "prediction_horizon": str(metadata["prediction_horizon"]),
            "classification_threshold": str(threshold),
            "feature_count": str(len(metadata["feature_list"])),  # type: ignore[arg-type]
            "model_family": model_family,
        }
    )

    with mlflow.start_run(
        experiment_id=experiment_id, run_name=f"{model_family}-{model_version}"
    ) as run:
        mlflow.log_params(parameters)
        mlflow.set_tags(
            {
                "dataset_version": dataset_version,
                "model_version": model_version,
                "model_family": model_family,
                "validation_status": "passed",
                **(extra_tags or {}),
            }
        )
        commit = git_commit()
        if commit:
            mlflow.set_tag("git_commit", commit)

        metrics = metadata["evaluation_metrics"]
        mlflow.log_metrics(flatten_scalars(metrics))  # type: ignore[arg-type]
        mlflow.log_dict(
            {"features": metadata["feature_list"]}, "reports/feature_list.json"
        )
        mlflow.log_dict(metrics, "reports/evaluation_report.json")
        mlflow.log_dict(
            {
                classifier: {
                    split: values["row_level"]["confusion_matrix"]
                    for split, values in split_metrics.items()
                }
                for classifier, split_metrics in metrics.items()  # type: ignore[union-attr]
            },
            "reports/confusion_matrices.json",
        )
        mlflow.log_artifact(str(source_manifest_path), artifact_path="dataset")
        mlflow.log_artifact(str(local_metadata_path), artifact_path="local-artifacts")
        mlflow.log_artifact(str(local_model_path), artifact_path="local-artifacts")

        signature = infer_signature(input_example, model.predict(input_example))
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=signature,
            input_example=input_example,
            pip_requirements=mlflow.sklearn.get_default_pip_requirements(
                include_cloudpickle=True
            ),
        )
        registered = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=config.registered_model_name,
            tags={
                "dataset_version": dataset_version,
                "validation_status": "passed",
                "model_family": model_family,
                **(extra_tags or {}),
            },
        )
        if alias:
            client.set_registered_model_alias(
                config.registered_model_name, alias, registered.version
            )
        return {
            "run_id": run.info.run_id,
            "experiment_id": experiment_id,
            "registered_model_name": config.registered_model_name,
            "registered_model_version": str(registered.version),
            "model_alias": alias or "",
        }


def track_baseline_run(
    *,
    config: MLflowTrackingConfig,
    model: Pipeline,
    metadata: dict[str, object],
    source_manifest_path: Path,
    local_model_path: Path,
    local_metadata_path: Path,
    input_example: pd.DataFrame,
) -> dict[str, str]:
    """Register a baseline and bootstrap champion only when none exists."""
    result = track_training_run(
        config=config,
        model=model,
        metadata=metadata,
        source_manifest_path=source_manifest_path,
        local_model_path=local_model_path,
        local_metadata_path=local_metadata_path,
        input_example=input_example,
        model_family="logistic_regression",
        alias=None,
    )
    client = MlflowClient(tracking_uri=config.tracking_uri)
    champion = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHAMPION_ALIAS
    )
    if champion is None:
        version = result["registered_model_version"]
        client.set_registered_model_alias(
            config.registered_model_name, CHAMPION_ALIAS, version
        )
        client.set_model_version_tag(
            config.registered_model_name,
            version,
            "promotion_status",
            "initial_champion",
        )
        result["model_alias"] = CHAMPION_ALIAS
    return result


def load_registered_model_context(
    config: MLflowTrackingConfig, *, alias: str | None = None, version: str | None = None
) -> RegisteredModelContext:
    """Load one exact registry version and its threshold/feature contract."""
    if (alias is None) == (version is None):
        raise ValueError("provide exactly one of alias or version")
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    # MinIO's Docker hostname is intentionally private to Compose. Force the
    # tracking server to proxy downloads instead of returning unreachable
    # presigned URLs to host-side clients.
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    mlflow.set_tracking_uri(config.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    if alias is not None:
        model_version = client.get_model_version_by_alias(
            config.registered_model_name, alias
        )
    else:
        model_version = client.get_model_version(
            config.registered_model_name, str(version)
        )
    run = client.get_run(model_version.run_id)
    try:
        threshold = float(run.data.params["classification_threshold"])
        dataset_version = run.data.params["dataset_version"]
        horizon = int(run.data.params["prediction_horizon"])
        local_version = run.data.params["model_version"]
        feature_path = client.download_artifacts(
            model_version.run_id, "reports/feature_list.json"
        )
        feature_payload = json.loads(Path(feature_path).read_text(encoding="utf-8"))
        features = feature_payload["features"]
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
        raise MlflowException(
            f"registered model version {model_version.version} has invalid serving metadata"
        ) from exc
    if not isinstance(features, list) or not features or not all(
        isinstance(feature, str) for feature in features
    ):
        raise MlflowException("registered model feature list is invalid")
    model = mlflow.sklearn.load_model(
        f"models:/{config.registered_model_name}/{model_version.version}"
    )
    if not callable(getattr(model, "predict_proba", None)):
        raise MlflowException("registered model does not support predict_proba")
    return RegisteredModelContext(
        model=model,
        model_name=config.registered_model_name,
        version=str(model_version.version),
        run_id=model_version.run_id,
        threshold=threshold,
        dataset_version=dataset_version,
        prediction_horizon=horizon,
        features=tuple(features),
        model_version=local_version,
    )
