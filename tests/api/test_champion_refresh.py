from __future__ import annotations

import threading

import numpy as np
from fastapi import FastAPI

import maintenance_prediction.api.app as api_module
from maintenance_prediction.api.app import ChampionRefresher, ModelBundle


class ValidModel:
    def predict_proba(self, frame):
        return np.tile([[0.75, 0.25]], (len(frame), 1))


class InvalidModel:
    def predict_proba(self, frame):
        return np.tile([[0.0, np.nan]], (len(frame), 1))


def _bundle(version: str, model=None) -> ModelBundle:
    return ModelBundle(
        model=model or ValidModel(),
        threshold=0.5,
        model_version=f"model-{version}",
        dataset_version="dataset-v1",
        prediction_horizon=30,
        features=("cycle", "sensor_01"),
        mlflow_model_version=version,
        mlflow_run_id=f"run-{version}",
    )


def _application(bundle: ModelBundle) -> FastAPI:
    application = FastAPI()
    application.state.model_bundle = bundle
    application.state.model_bundle_lock = threading.RLock()
    application.state.model_refresh_error = None
    return application


def test_refresh_atomically_swaps_a_valid_new_champion(monkeypatch) -> None:
    application = _application(_bundle("1"))
    monkeypatch.setattr(api_module, "get_mlflow_champion_version", lambda: "2")
    monkeypatch.setattr(api_module, "load_mlflow_champion_bundle", lambda: _bundle("2"))

    changed = ChampionRefresher(application, 30).refresh_once()

    assert changed
    assert application.state.model_bundle.mlflow_model_version == "2"
    assert application.state.model_refresh_error is None


def test_failed_refresh_keeps_previous_champion(monkeypatch) -> None:
    original = _bundle("1")
    application = _application(original)
    monkeypatch.setattr(api_module, "get_mlflow_champion_version", lambda: "2")
    monkeypatch.setattr(
        api_module,
        "load_mlflow_champion_bundle",
        lambda: _bundle("2", InvalidModel()),
    )

    changed = ChampionRefresher(application, 30).refresh_once()

    assert not changed
    assert application.state.model_bundle is original
    assert application.state.model_refresh_error
