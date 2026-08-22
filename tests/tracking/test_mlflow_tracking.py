from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from maintenance_prediction.tracking.mlflow_tracking import MLflowTrackingConfig
from maintenance_prediction.training.baseline import TARGET_COLUMN, train_baseline


def _write_prepared_dataset(processed_dir: Path) -> None:
    processed_dir.mkdir()
    frames: dict[str, pd.DataFrame] = {}
    for split_index, split_name in enumerate(("train", "validation", "test")):
        rows: list[dict[str, object]] = []
        for asset_number in range(1, 5):
            maximum_cycle = 8 + asset_number
            for cycle in range(1, maximum_cycle + 1):
                rul = maximum_cycle - cycle
                rows.append(
                    {
                        "cycle": cycle,
                        "sensor_01": cycle + asset_number + split_index * 0.1,
                        "sensor_02": 7.0,
                        "sensor_03": np.nan if cycle == 2 else float(rul),
                        "asset_id": f"{split_name}:{asset_number:03d}",
                        "rul": rul,
                        TARGET_COLUMN: int(rul <= 2),
                    }
                )
        frames[split_name] = pd.DataFrame(rows)
        frames[split_name].to_parquet(
            processed_dir / f"{split_name}.parquet", index=False
        )

    manifest = {
        "dataset_version": "dataset-test-v1",
        "source_checksum": "a" * 64,
        "configuration": {"horizon": 2},
        "asset_ids": {
            **{
                name: sorted(frame["asset_id"].unique().tolist())
                for name, frame in frames.items()
            },
            "simulation": ["simulation:001"],
        },
        "row_counts": {
            **{name: len(frame) for name, frame in frames.items()},
            "simulation": 1,
        },
    }
    (processed_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_tracking_registers_model_and_logs_complete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed_dir = tmp_path / "processed"
    _write_prepared_dataset(processed_dir)
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_dir = tmp_path / "mlflow-artifacts"
    artifact_dir.mkdir()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "failure-prediction-test")
    monkeypatch.setenv("MLFLOW_REGISTERED_MODEL_NAME", "failure-baseline-test")
    monkeypatch.setenv(
        "MLFLOW_EXPERIMENT_ARTIFACT_LOCATION", artifact_dir.as_uri()
    )

    train_baseline(
        processed_dir,
        tmp_path / "models",
        seed=42,
        model_version="tracked-test",
        track_with_mlflow=True,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("failure-prediction-test")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["dataset_version"] == "dataset-test-v1"
    assert run.data.params["classification_threshold"]
    assert run.data.params["logistic_regression.max_iter"] == "2000"
    assert "logistic_regression.train.row_level.f1" in run.data.metrics
    assert "logistic_regression.validation.row_level.pr_auc" in run.data.metrics
    assert "logistic_regression.test.row_level.roc_auc" in run.data.metrics

    root_artifacts = {item.path for item in client.list_artifacts(run.info.run_id)}
    assert {"dataset", "local-artifacts", "reports"}.issubset(root_artifacts)
    report_artifacts = {
        item.path for item in client.list_artifacts(run.info.run_id, "reports")
    }
    assert {
        "reports/confusion_matrices.json",
        "reports/evaluation_report.json",
        "reports/feature_list.json",
    }.issubset(report_artifacts)

    versions = client.search_model_versions("name = 'failure-baseline-test'")
    assert len(versions) == 1
    champion = client.get_model_version_by_alias(
        "failure-baseline-test", "champion"
    )
    assert champion.version == versions[0].version
    with pytest.raises(Exception):
        client.get_model_version_by_alias("failure-baseline-test", "challenger")


def test_environment_configuration_uses_stable_registry_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_REGISTERED_MODEL_NAME", "stable-test-model")

    assert MLflowTrackingConfig.from_env().registered_model_name == "stable-test-model"
