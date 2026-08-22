from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import maintenance_prediction.orchestration.ml_pipeline as pipeline
from maintenance_prediction.orchestration.ml_pipeline import (
    apply_promotion_decision,
    safe_run_version,
    save_pipeline_summary,
)
from maintenance_prediction.tracking.mlflow_tracking import MLflowTrackingConfig


class SummaryStore:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def head(self, key: str):
        return None if key not in self.objects else {"ContentLength": len(self.objects[key])}

    def read_bytes(self, key: str) -> bytes:
        return self.objects[key]

    def put_file_immutable(self, path: Path, key: str) -> str:
        self.objects[key] = path.read_bytes()
        return "uploaded"


def test_versioned_summary_is_idempotent() -> None:
    store = SummaryStore()
    summary = {
        "dataset_version": "dataset-v1",
        "airflow_run_id": "manual__2030-01-01T00:00:00+00:00",
        "promotion_decision": "rejected",
    }

    first = save_pipeline_summary(summary, store)  # type: ignore[arg-type]
    second = save_pipeline_summary(summary, store)  # type: ignore[arg-type]

    assert first["action"] == "uploaded"
    assert second["action"] == "reused"
    assert first["key"] == second["key"]
    assert json.loads(store.objects[str(first["key"])]) == summary
    assert ":" not in safe_run_version(str(summary["airflow_run_id"]))


def test_rejection_is_a_successful_idempotent_decision(
    tmp_path: Path, monkeypatch
) -> None:
    report_path = tmp_path / "comparison.json"
    report_path.write_text(
        json.dumps(
            {
                "approved_for_promotion": False,
                "challenger": {"version": "2"},
            }
        ),
        encoding="utf-8",
    )
    aliases = {
        "champion": SimpleNamespace(version="1"),
        "challenger": SimpleNamespace(version="2"),
    }
    rejected: list[str] = []

    class FakeClient:
        def __init__(self, **_):
            pass

        def get_model_version_by_alias(self, _name, alias):
            return aliases[alias]

    monkeypatch.setattr(pipeline, "MlflowClient", FakeClient)
    monkeypatch.setattr(
        pipeline,
        "get_model_version_by_alias_or_none",
        lambda _client, _name, alias: aliases.get(alias),
    )
    monkeypatch.setattr(
        pipeline,
        "reject_challenger",
        lambda reason, *_args: rejected.append(reason) or "2",
    )
    config = MLflowTrackingConfig("sqlite:///unused", registered_model_name="model")

    result = apply_promotion_decision(report_path, config)

    assert result == {"decision": "rejected", "champion_version": "1"}
    assert rejected == ["automated promotion gates rejected challenger"]
