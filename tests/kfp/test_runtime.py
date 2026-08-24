from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from maintenance_prediction.kfp_pipeline import runtime
from maintenance_prediction.kfp_pipeline.trigger import (
    KfpTriggerConfig,
    deterministic_run_name,
    trigger_kfp_pipeline,
    trigger_object_key,
)


class MemoryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def head(self, key: str):
        return None if key not in self.objects else {"ContentLength": len(self.objects[key])}

    def read_bytes(self, key: str) -> bytes:
        return self.objects[key]

    def put_file_immutable(self, path: Path, key: str, expected_checksum: str) -> str:
        payload = path.read_bytes()
        if key in self.objects:
            assert self.objects[key] == payload
            return "reused"
        self.objects[key] = payload
        return "uploaded"


class FakeKfpClient:
    def __init__(self) -> None:
        self.runs: list[SimpleNamespace] = []
        self.created = 0

    def list_runs(self, **_):
        return SimpleNamespace(runs=self.runs)

    def create_run_from_pipeline_package(self, *_args, **kwargs):
        self.created += 1
        run = SimpleNamespace(run_id="kfp-run-1", display_name=kwargs["run_name"])
        self.runs.append(run)
        return run


def test_artifact_paths_are_versioned_and_stable() -> None:
    key = trigger_object_key("dataset-v1", "manual__2030-01-01T00:00:00+00:00")
    assert key.startswith("kfp-triggers/dataset-v1/")
    assert key.endswith("/trigger.json")
    assert ":" not in key
    assert deterministic_run_name("abcdef123456789", "run:one") == deterministic_run_name(
        "abcdef123456789", "run:one"
    )


def test_airflow_trigger_is_idempotent_for_same_dataset_and_run(tmp_path: Path) -> None:
    package = tmp_path / "pipeline.yaml"
    package.write_text("pipeline", encoding="utf-8")
    config = KfpTriggerConfig("http://kfp", package)
    store = MemoryStore()
    client = FakeKfpClient()

    first = trigger_kfp_pipeline("dataset-v1", "airflow-run-1", store, config, client)  # type: ignore[arg-type]
    second = trigger_kfp_pipeline("dataset-v1", "airflow-run-1", store, config, client)  # type: ignore[arg-type]

    assert first["action"] == "submitted"
    assert second["action"] == "reused"
    assert first["kfp_run_id"] == second["kfp_run_id"] == "kfp-run-1"
    assert client.created == 1


def test_rejected_decision_still_produces_summary(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_save(summary, _store):
        captured.update(summary)
        return {"key": "pipeline-runs/v/run/summary.json", "summary": summary}

    monkeypatch.setattr(runtime, "storage_from_env", lambda: object())
    monkeypatch.setattr(runtime, "save_pipeline_summary", fake_save)
    result = runtime.finalize_summary(
        dataset_version="v",
        airflow_run_id="airflow",
        kfp_run_id="kfp",
        mlflow_run_id="mlflow",
        registered_model_version="2",
        evaluation_run_id="evaluation",
        metrics_json=json.dumps({"gates": {"pr_auc": {"passed": False}}}),
        decision="rejected",
        champion_version="1",
        serving_run_id="champion-run",
        smoke_json=json.dumps({"status": "passed"}),
    )
    assert result["summary"]["promotion_decision"] == "rejected"
    assert captured["stages"]["promotion"] == "rejected"
