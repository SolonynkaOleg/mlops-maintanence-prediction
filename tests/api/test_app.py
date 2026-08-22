from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

import maintenance_prediction.api.app as api_module
from maintenance_prediction.api.app import create_app, load_model_bundle
from maintenance_prediction.training.baseline import build_model_pipeline


@pytest.fixture
def serving_files(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    features = ["cycle", "sensor_01"]
    training = pd.DataFrame(
        {
            "cycle": [1, 2, 3, 4, 5, 6],
            "sensor_01": [0.1, 0.2, None, 0.7, 0.8, 0.9],
        }
    )
    target = pd.Series([0, 0, 0, 1, 1, 1])
    model = build_model_pipeline(
        LogisticRegression(class_weight="balanced", solver="liblinear", random_state=42)
    )
    model.fit(training, target)

    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(model, model_path)
    metadata_path.write_text(
        json.dumps(
            {
                "model_version": "unit-test-v1",
                "dataset_version": "dataset-test-v1",
                "prediction_horizon": 30,
                "feature_list": features,
                "threshold_selection": {"threshold": 0.6},
            }
        ),
        encoding="utf-8",
    )
    return model_path, metadata_path, features


def test_single_and_batch_prediction_formatting(
    serving_files: tuple[Path, Path, list[str]],
) -> None:
    model_path, metadata_path, _ = serving_files
    with TestClient(create_app(model_path, metadata_path)) as client:
        single = client.post("/predict", json={"cycle": 6, "sensor_01": 0.9})
        batch = client.post(
            "/predict",
            json=[
                {"cycle": 1, "sensor_01": 0.1},
                {"cycle": 6, "sensor_01": None},
            ],
        )

    assert single.status_code == 200
    assert batch.status_code == 200
    assert len(single.json()["predictions"]) == 1
    assert len(batch.json()["predictions"]) == 2
    prediction = single.json()["predictions"][0]
    assert set(prediction) == {
        "failure_probability",
        "prediction",
        "threshold",
        "model_version",
        "prediction_horizon",
        "mlflow_model_version",
        "mlflow_run_id",
    }
    assert 0.0 <= prediction["failure_probability"] <= 1.0
    assert prediction["prediction"] in (0, 1)
    assert prediction["threshold"] == 0.6
    assert prediction["model_version"] == "unit-test-v1"
    assert prediction["prediction_horizon"] == 30
    assert single.headers["X-Instance-ID"]


def test_configurable_maximum_batch_size(
    serving_files: tuple[Path, Path, list[str]],
) -> None:
    model_path, metadata_path, _ = serving_files
    app = create_app(model_path, metadata_path, maximum_batch_size=1)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=[
                {"cycle": 1, "sensor_01": 0.1},
                {"cycle": 2, "sensor_01": 0.2},
            ],
        )
        info = client.get("/model-info")

    assert response.status_code == 422
    assert "maximum is 1" in response.text
    assert info.json()["maximum_batch_size"] == 1


@pytest.mark.parametrize(
    ("payload", "expected_text"),
    [
        ({"cycle": 4}, "missing_features"),
        (
            {"cycle": 4, "sensor_01": 0.5, "rul": 10},
            "fields",
        ),
        (
            {"cycle": 4, "sensor_01": 0.5, "source_split": 1},
            "fields",
        ),
        (
            {"cycle": 4, "sensor_01": 0.5, "unknown_sensor": 1},
            "unexpected_features",
        ),
        ([], "at least one record"),
    ],
)
def test_request_validation_rejects_invalid_contract(
    serving_files: tuple[Path, Path, list[str]],
    payload: object,
    expected_text: str,
) -> None:
    model_path, metadata_path, _ = serving_files
    with TestClient(create_app(model_path, metadata_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert expected_text in response.text
    assert "Traceback" not in response.text


def test_health_model_info_and_generated_openapi(
    serving_files: tuple[Path, Path, list[str]],
) -> None:
    model_path, metadata_path, features = serving_files
    with TestClient(create_app(model_path, metadata_path)) as client:
        live = client.get("/health/live")
        ready = client.get("/health/ready")
        info = client.get("/model-info")
        contract = client.get("/openapi.json")

    assert live.json() == {"status": "alive"}
    assert ready.json() == {"status": "ready", "model_version": "unit-test-v1"}
    assert info.json()["expected_features"] == features
    assert info.json()["dataset_version"] == "dataset-test-v1"
    assert contract.status_code == 200
    assert {"/predict", "/health/live", "/health/ready", "/model-info"}.issubset(
        contract.json()["paths"]
    )


def test_model_loading_failure_is_safe_and_not_ready(tmp_path: Path) -> None:
    with TestClient(
        create_app(tmp_path / "missing.joblib", tmp_path / "missing.json")
    ) as client:
        live = client.get("/health/live")
        ready = client.get("/health/ready")
        predict = client.post("/predict", json={"cycle": 1})

    assert live.status_code == 200
    assert ready.status_code == 503
    assert predict.status_code == 503
    assert ready.json() == {"detail": "model is not ready"}
    assert "Traceback" not in ready.text
    assert ready.headers["X-Instance-ID"]


def test_invalid_batch_configuration_keeps_replica_unready(
    serving_files: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path, metadata_path, _ = serving_files
    monkeypatch.setenv("MAX_PREDICTION_BATCH_SIZE", "zero")
    with TestClient(create_app(model_path, metadata_path)) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/health/ready")

    assert ready.status_code == 503
    assert ready.json() == {"detail": "model is not ready"}


def test_real_saved_artifact_serves_prediction() -> None:
    project_root = Path(__file__).resolve().parents[2]
    model_path = project_root / "artifacts/models/baseline-v1.joblib"
    metadata_path = project_root / "artifacts/models/baseline-v1.metadata.json"
    test_path = project_root / "data/processed/test.parquet"
    if not all(path.is_file() for path in (model_path, metadata_path, test_path)):
        pytest.skip("real prepared data and trained baseline artifacts are not available")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    source = pd.read_parquet(test_path, columns=metadata["feature_list"]).iloc[0]
    record = {
        feature: None if pd.isna(source[feature]) else float(source[feature])
        for feature in metadata["feature_list"]
    }
    with TestClient(create_app(model_path, metadata_path)) as client:
        response = client.post("/predict", json=record)

    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["model_version"] == metadata["model_version"]
    assert prediction["threshold"] == metadata["threshold_selection"]["threshold"]
    assert prediction["prediction_horizon"] == metadata["prediction_horizon"]


def test_mlflow_champion_metadata_is_exposed(
    serving_files: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path, metadata_path, _ = serving_files
    local = load_model_bundle(model_path, metadata_path)
    champion = api_module.ModelBundle(
        model=local.model,
        threshold=local.threshold,
        model_version=local.model_version,
        dataset_version=local.dataset_version,
        prediction_horizon=local.prediction_horizon,
        features=local.features,
        mlflow_model_version="7",
        mlflow_run_id="run-champion-7",
    )
    monkeypatch.setattr(api_module, "load_mlflow_champion_bundle", lambda: champion)

    with TestClient(create_app(model_source="mlflow")) as client:
        info = client.get("/model-info")

    assert info.status_code == 200
    assert info.json()["mlflow_model_version"] == "7"
    assert info.json()["mlflow_run_id"] == "run-champion-7"
