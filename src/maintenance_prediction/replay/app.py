"""Control and observability API for production telemetry replay."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from maintenance_prediction.maintenance.prioritization import (
    MaintenancePrioritizer,
    PriorityConfig,
)
from maintenance_prediction.replay.client import HttpPredictionClient
from maintenance_prediction.replay.repository import ReplayRepository
from maintenance_prediction.replay.service import ReplayEngine, ReplayWorker
from maintenance_prediction.replay.source import (
    load_replay_dataset,
    resolve_replay_dataset_version,
)
from maintenance_prediction.storage.s3 import S3ObjectStore, S3Settings


class StartRequest(BaseModel):
    speed: float | None = Field(default=None, gt=0)
    batch_size: int | None = Field(default=None, gt=0)


class AssetMetadataRequest(BaseModel):
    criticality: Literal["low", "medium", "high", "critical"]
    downtime_cost_per_hour: float = Field(ge=0)
    maintenance_cost: float = Field(ge=0)
    location: str = Field(min_length=1, max_length=128)


def _require_engine(request: Request) -> ReplayEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="replay is not ready",
        )
    return engine


def _require_prioritizer(request: Request) -> MaintenancePrioritizer:
    prioritizer = getattr(request.app.state, "prioritizer", None)
    if prioritizer is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="maintenance prioritization is not ready",
        )
    return prioritizer


def create_replay_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.engine = None
        application.state.worker = None
        application.state.prioritizer = None
        application.state.loading_error = None
        try:
            client = HttpPredictionClient(
                os.getenv("PREDICTION_API_URL", "http://load-balancer:8080"),
                float(os.getenv("REPLAY_REQUEST_TIMEOUT_SECONDS", "30")),
            )
            contract = client.model_contract()
            store = S3ObjectStore(S3Settings.from_env())
            dataset_version = resolve_replay_dataset_version(
                store,
                os.getenv("REPLAY_DATASET_VERSION"),
                contract.dataset_version,
            )
            dataset = load_replay_dataset(
                store,
                dataset_version,
                list(contract.features),
                contract.horizon,
            )
            repository = ReplayRepository(os.environ["REPLAY_DATABASE_URL"])
            engine = ReplayEngine(
                dataset,
                client,
                repository,
                default_speed=float(os.getenv("REPLAY_SPEED", "10")),
                default_batch_size=int(os.getenv("REPLAY_BATCH_SIZE", "32")),
            )
            prioritizer = MaintenancePrioritizer(
                repository,
                dataset_version,
                (event.asset_id for event in dataset.events),
                PriorityConfig.from_env(),
            )
            worker = ReplayWorker(engine)
            application.state.engine = engine
            application.state.prioritizer = prioritizer
            application.state.worker = worker
            worker.start()
        except Exception as exc:
            application.state.loading_error = str(exc)
        yield
        worker = application.state.worker
        if worker is not None:
            worker.stop()

    application = FastAPI(
        title="Maintenance Telemetry Replay API",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health/live")
    def live():
        return {"status": "alive"}

    @application.get("/health/ready")
    def ready(request: Request):
        _require_engine(request)
        return {"status": "ready"}

    @application.post("/replay/start")
    def start(payload: StartRequest, request: Request):
        return _require_engine(request).start(payload.speed, payload.batch_size)

    @application.post("/replay/pause")
    def pause(request: Request):
        return _require_engine(request).pause()

    @application.post("/replay/resume")
    def resume(request: Request):
        return _require_engine(request).resume()

    @application.post("/replay/reset")
    def reset(request: Request):
        return _require_engine(request).reset()

    @application.get("/replay/status")
    def replay_status(request: Request):
        return _require_engine(request).status()

    @application.get("/replay/predictions")
    def recent_predictions(request: Request, limit: int = Query(20, ge=1, le=500)):
        return {"predictions": _require_engine(request).repository.recent(limit)}

    @application.get("/replay/labels")
    def labels(request: Request):
        return _require_engine(request).repository.label_counts()

    @application.get("/replay/metrics")
    def metrics(request: Request):
        return _require_engine(request).metrics()

    @application.post("/maintenance/plan")
    def maintenance_plan(
        request: Request, limit: int | None = Query(default=None, ge=1, le=1000)
    ):
        return _require_prioritizer(request).create_plan(limit)

    @application.get("/maintenance/plans/latest")
    def latest_maintenance_plan(request: Request):
        plan = _require_engine(request).repository.latest_maintenance_plan()
        if plan is None:
            raise HTTPException(status_code=404, detail="no maintenance plan exists")
        return plan

    @application.put("/maintenance/assets/{asset_id}/metadata")
    def replace_asset_metadata(
        asset_id: str, payload: AssetMetadataRequest, request: Request
    ):
        try:
            return _require_prioritizer(request).replace_metadata(
                asset_id=asset_id,
                criticality=payload.criticality,
                downtime_cost_per_hour=payload.downtime_cost_per_hour,
                maintenance_cost=payload.maintenance_cost,
                location=payload.location,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return application


app = create_replay_app()
