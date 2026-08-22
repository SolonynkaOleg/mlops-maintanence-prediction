"""FastAPI application serving the fitted maintenance prediction baseline."""

from __future__ import annotations

import math
import os
import socket
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, RootModel, StrictFloat, StrictInt

DEFAULT_MODEL_PATH = Path("artifacts/models/baseline-v1.joblib")
DEFAULT_METADATA_PATH = Path("artifacts/models/baseline-v1.metadata.json")
MODEL_PATH_ENV = "MODEL_ARTIFACT_PATH"
METADATA_PATH_ENV = "MODEL_METADATA_PATH"
MODEL_SOURCE_ENV = "MODEL_SOURCE"
MAX_BATCH_SIZE_ENV = "MAX_PREDICTION_BATCH_SIZE"
INSTANCE_ID_ENV = "INSTANCE_ID"
DEFAULT_MAX_BATCH_SIZE = 256
CHAMPION_REFRESH_INTERVAL_ENV = "CHAMPION_REFRESH_INTERVAL_SECONDS"

TelemetryValue = Annotated[StrictFloat | StrictInt | None, "numeric telemetry value"]
TelemetryRecord = dict[str, TelemetryValue]


class PredictionPayload(RootModel[TelemetryRecord | list[TelemetryRecord]]):
    """One telemetry record or a batch of telemetry records."""


class PredictionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    failure_probability: float
    prediction: int
    threshold: float
    model_version: str
    prediction_horizon: int
    mlflow_model_version: str | None = None
    mlflow_run_id: str | None = None


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predictions: list[PredictionItem]


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(HealthResponse):
    model_version: str


class ModelInfoResponse(BaseModel):
    model_version: str
    dataset_version: str
    prediction_horizon: int
    threshold: float
    expected_features: list[str]
    mlflow_model_version: str | None = None
    mlflow_run_id: str | None = None
    instance_id: str
    maximum_batch_size: int


class ModelLoadingError(RuntimeError):
    """Raised for safe, actionable model configuration failures."""


@dataclass(frozen=True)
class ModelBundle:
    model: object
    threshold: float
    model_version: str
    dataset_version: str
    prediction_horizon: int
    features: tuple[str, ...]
    mlflow_model_version: str | None = None
    mlflow_run_id: str | None = None
    inference_lock: threading.Lock = field(
        default_factory=threading.Lock, compare=False, repr=False
    )


def _load_metadata(path: Path) -> dict[str, object]:
    import json

    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ModelLoadingError(f"model metadata not found: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadingError(f"model metadata is unreadable: {path}") from exc
    if not isinstance(metadata, dict):
        raise ModelLoadingError("model metadata must be a JSON object")
    return metadata


def load_model_bundle(model_path: Path, metadata_path: Path) -> ModelBundle:
    """Load and cross-check the fitted pipeline and its serving metadata."""
    metadata = _load_metadata(metadata_path)
    required = (
        "model_version",
        "dataset_version",
        "prediction_horizon",
        "feature_list",
        "threshold_selection",
    )
    missing = [name for name in required if name not in metadata]
    if missing:
        raise ModelLoadingError(
            "model metadata is missing required field(s): " + ", ".join(missing)
        )

    threshold_selection = metadata["threshold_selection"]
    if not isinstance(threshold_selection, dict) or "threshold" not in threshold_selection:
        raise ModelLoadingError("model metadata has no selected threshold")
    threshold = threshold_selection["threshold"]
    horizon = metadata["prediction_horizon"]
    features = metadata["feature_list"]
    if not isinstance(threshold, (int, float)) or not 0 <= float(threshold) <= 1:
        raise ModelLoadingError("model threshold must be between 0 and 1")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ModelLoadingError("prediction horizon must be a positive integer")
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(feature, str) for feature in features)
    ):
        raise ModelLoadingError("expected feature list is invalid")

    try:
        model = joblib.load(model_path)
    except FileNotFoundError as exc:
        raise ModelLoadingError(f"model artifact not found: {model_path}") from exc
    except Exception as exc:
        raise ModelLoadingError(f"model artifact could not be loaded: {model_path}") from exc
    if not callable(getattr(model, "predict_proba", None)):
        raise ModelLoadingError("model artifact does not support probability prediction")
    trained_features = getattr(model, "feature_names_in_", None)
    if trained_features is not None and list(trained_features) != features:
        raise ModelLoadingError("artifact features do not match model metadata")

    return ModelBundle(
        model=model,
        threshold=float(threshold),
        model_version=str(metadata["model_version"]),
        dataset_version=str(metadata["dataset_version"]),
        prediction_horizon=horizon,
        features=tuple(features),
    )


def load_mlflow_champion_bundle() -> ModelBundle:
    """Load the frozen model version currently referenced by champion."""
    try:
        from maintenance_prediction.tracking.mlflow_tracking import (
            CHAMPION_ALIAS,
            MLflowTrackingConfig,
            load_registered_model_context,
        )

        context = load_registered_model_context(
            MLflowTrackingConfig.from_env(), alias=CHAMPION_ALIAS
        )
    except Exception as exc:
        raise ModelLoadingError("MLflow champion could not be loaded") from exc
    return ModelBundle(
        model=context.model,
        threshold=context.threshold,
        model_version=context.model_version,
        dataset_version=context.dataset_version,
        prediction_horizon=context.prediction_horizon,
        features=context.features,
        mlflow_model_version=context.version,
        mlflow_run_id=context.run_id,
    )


def get_mlflow_champion_version() -> str:
    from mlflow import MlflowClient

    from maintenance_prediction.tracking.mlflow_tracking import (
        CHAMPION_ALIAS,
        MLflowTrackingConfig,
    )

    config = MLflowTrackingConfig.from_env()
    version = MlflowClient(tracking_uri=config.tracking_uri).get_model_version_by_alias(
        config.registered_model_name, CHAMPION_ALIAS
    )
    return str(version.version)


def validate_serving_bundle(bundle: ModelBundle) -> None:
    """Run a minimal compatibility inference before a bundle can be served."""
    sample = pd.DataFrame([{feature: 0.0 for feature in bundle.features}])
    probabilities = bundle.model.predict_proba(sample)
    probability = float(probabilities[0, 1])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ModelLoadingError("candidate champion failed inference validation")


class ChampionRefresher:
    """Periodically replace the served champion only after full validation."""

    def __init__(self, application: FastAPI, interval_seconds: float) -> None:
        self.application = application
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="champion-refresher"
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=min(self.interval_seconds + 1, 20))

    def refresh_once(self) -> bool:
        lock = self.application.state.model_bundle_lock
        with lock:
            current = self.application.state.model_bundle
        if current is None:
            return False
        try:
            target_version = get_mlflow_champion_version()
            if current.mlflow_model_version == target_version:
                self.application.state.model_refresh_error = None
                return False
            candidate = load_mlflow_champion_bundle()
            if candidate.mlflow_model_version != target_version:
                raise ModelLoadingError("champion alias changed during model refresh")
            validate_serving_bundle(candidate)
        except Exception as exc:
            self.application.state.model_refresh_error = str(exc)
            return False
        with lock:
            self.application.state.model_bundle = candidate
            self.application.state.model_refresh_error = None
        return True

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self.refresh_once()


def _is_forbidden_field(field: str) -> bool:
    normalized = field.lower()
    return (
        "target" in normalized
        or "rul" in normalized
        or "split" in normalized
        or normalized.startswith("failure_")
    )


def _validated_records(
    payload: PredictionPayload, bundle: ModelBundle, maximum_batch_size: int
) -> list[dict[str, float | int | None]]:
    records = payload.root if isinstance(payload.root, list) else [payload.root]
    if not records:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="prediction batch must contain at least one record",
        )
    if len(records) > maximum_batch_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"prediction batch contains {len(records)} records; "
                f"maximum is {maximum_batch_size}"
            ),
        )

    expected = set(bundle.features)
    validated: list[dict[str, float | int | None]] = []
    for index, record in enumerate(records):
        supplied = set(record)
        forbidden = sorted(field for field in supplied if _is_forbidden_field(field))
        if forbidden:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "record": index,
                    "message": "target, RUL, failure-label, and split fields are forbidden",
                    "fields": forbidden,
                },
            )
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        if missing or unexpected:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "record": index,
                    "message": "record features do not match the model contract",
                    "missing_features": missing,
                    "unexpected_features": unexpected,
                },
            )
        non_finite = sorted(
            field
            for field, value in record.items()
            if value is not None and not math.isfinite(float(value))
        )
        if non_finite:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "record": index,
                    "message": "feature values must be finite numbers or null",
                    "fields": non_finite,
                },
            )
        validated.append({feature: record[feature] for feature in bundle.features})
    return validated


def _require_bundle(request: Request) -> ModelBundle:
    lock = getattr(request.app.state, "model_bundle_lock", None)
    if lock is None:
        bundle = None
    else:
        with lock:
            bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="model is not ready",
        )
    return bundle


def create_app(
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    model_source: str | None = None,
    maximum_batch_size: int | None = None,
) -> FastAPI:
    """Create an API whose model is loaded once during its lifespan startup."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        explicit_local_paths = model_path is not None or metadata_path is not None
        configured_source = (
            "local"
            if explicit_local_paths
            else (model_source or os.getenv(MODEL_SOURCE_ENV, "mlflow")).lower()
        )
        application.state.model_bundle = None
        application.state.model_bundle_lock = threading.RLock()
        application.state.model_loading_error = None
        application.state.model_refresh_error = None
        application.state.champion_refresher = None
        try:
            configured_batch_size = maximum_batch_size
            if configured_batch_size is None:
                try:
                    configured_batch_size = int(
                        os.getenv(MAX_BATCH_SIZE_ENV, str(DEFAULT_MAX_BATCH_SIZE))
                    )
                except ValueError as exc:
                    raise ModelLoadingError(
                        f"{MAX_BATCH_SIZE_ENV} must be a positive integer"
                    ) from exc
            if configured_batch_size <= 0:
                raise ModelLoadingError(
                    f"{MAX_BATCH_SIZE_ENV} must be a positive integer"
                )
            application.state.maximum_batch_size = configured_batch_size
            if configured_source == "mlflow":
                application.state.model_bundle = load_mlflow_champion_bundle()
            elif configured_source == "local":
                configured_model_path = model_path or Path(
                    os.getenv(MODEL_PATH_ENV, str(DEFAULT_MODEL_PATH))
                )
                configured_metadata_path = metadata_path or Path(
                    os.getenv(METADATA_PATH_ENV, str(DEFAULT_METADATA_PATH))
                )
                application.state.model_bundle = load_model_bundle(
                    configured_model_path, configured_metadata_path
                )
            else:
                raise ModelLoadingError("MODEL_SOURCE must be 'mlflow' or 'local'")
        except ModelLoadingError as exc:
            application.state.model_loading_error = str(exc)
        if configured_source == "mlflow" and application.state.model_bundle is not None:
            try:
                refresh_interval = float(
                    os.getenv(CHAMPION_REFRESH_INTERVAL_ENV, "30")
                )
                if refresh_interval <= 0:
                    raise ValueError
            except ValueError:
                application.state.model_loading_error = (
                    f"{CHAMPION_REFRESH_INTERVAL_ENV} must be positive"
                )
                application.state.model_bundle = None
            else:
                refresher = ChampionRefresher(application, refresh_interval)
                application.state.champion_refresher = refresher
                refresher.start()
        yield
        refresher = application.state.champion_refresher
        if refresher is not None:
            refresher.stop()
        with application.state.model_bundle_lock:
            application.state.model_bundle = None

    application = FastAPI(
        title="Intelligent Maintenance Prediction API",
        version="1.0.0",
        description="Stateless inference for the fitted C-MAPSS FD001 baseline.",
        lifespan=lifespan,
    )
    application.state.instance_id = os.getenv(INSTANCE_ID_ENV) or socket.gethostname()
    application.state.maximum_batch_size = maximum_batch_size or DEFAULT_MAX_BATCH_SIZE

    @application.middleware("http")
    async def add_instance_identifier(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Instance-ID"] = request.app.state.instance_id
        return response

    @application.get("/health/live", response_model=HealthResponse, tags=["health"])
    def live() -> HealthResponse:
        return HealthResponse(status="alive")

    @application.get(
        "/health/ready",
        response_model=ReadyResponse,
        responses={503: {"description": "Model is not loaded"}},
        tags=["health"],
    )
    def ready(request: Request) -> ReadyResponse:
        bundle = _require_bundle(request)
        return ReadyResponse(status="ready", model_version=bundle.model_version)

    @application.get(
        "/model-info",
        response_model=ModelInfoResponse,
        responses={503: {"description": "Model is not loaded"}},
        tags=["model"],
    )
    def model_info(request: Request) -> ModelInfoResponse:
        bundle = _require_bundle(request)
        return ModelInfoResponse(
            model_version=bundle.model_version,
            dataset_version=bundle.dataset_version,
            prediction_horizon=bundle.prediction_horizon,
            threshold=bundle.threshold,
            expected_features=list(bundle.features),
            mlflow_model_version=bundle.mlflow_model_version,
            mlflow_run_id=bundle.mlflow_run_id,
            instance_id=request.app.state.instance_id,
            maximum_batch_size=request.app.state.maximum_batch_size,
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            422: {"description": "Telemetry does not match the model contract"},
            503: {"description": "Model is not loaded"},
        },
        tags=["prediction"],
    )
    def predict(payload: PredictionPayload, request: Request) -> PredictionResponse:
        bundle = _require_bundle(request)
        records = _validated_records(
            payload, bundle, request.app.state.maximum_batch_size
        )
        try:
            with bundle.inference_lock:
                probabilities = bundle.model.predict_proba(
                    pd.DataFrame(records, columns=bundle.features)
                )[:, 1]
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="prediction could not be completed",
            ) from exc
        return PredictionResponse(
            predictions=[
                PredictionItem(
                    failure_probability=float(probability),
                    prediction=int(probability >= bundle.threshold),
                    threshold=bundle.threshold,
                    model_version=bundle.model_version,
                    prediction_horizon=bundle.prediction_horizon,
                    mlflow_model_version=bundle.mlflow_model_version,
                    mlflow_run_id=bundle.mlflow_run_id,
                )
                for probability in probabilities
            ]
        )

    return application


app = create_app()
