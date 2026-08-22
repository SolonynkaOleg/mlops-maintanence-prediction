from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from sklearn.linear_model import LogisticRegression

import maintenance_prediction.training.champion_challenger as governance
from maintenance_prediction.tracking.mlflow_tracking import (
    MLflowTrackingConfig,
    RegisteredModelContext,
)
from maintenance_prediction.training.baseline import build_model_pipeline
from maintenance_prediction.training.champion_challenger import (
    ModelGovernanceError,
    PromotionRejectedError,
    PromotionRules,
)


class FakeClient:
    def __init__(self) -> None:
        self.aliases = {"champion": "1", "challenger": "2"}
        self.versions = {
            "1": SimpleNamespace(
                version="1",
                run_id="run-1",
                tags={"model_family": "logistic_regression", "validation_status": "passed"},
            ),
            "2": SimpleNamespace(
                version="2",
                run_id="run-2",
                tags={"model_family": "random_forest", "validation_status": "passed"},
            ),
        }
        self.tags: dict[tuple[str, str], str] = {}

    def get_model_version_by_alias(self, _name: str, alias: str):
        if alias not in self.aliases:
            raise MlflowException("missing alias")
        return self.versions[self.aliases[alias]]

    def search_model_versions(self, _query: str):
        return list(self.versions.values())

    def get_run(self, run_id: str):
        family = "logistic_regression" if run_id == "run-1" else "random_forest"
        return SimpleNamespace(
            data=SimpleNamespace(
                tags={"model_family": family, "validation_status": "passed"}
            )
        )

    def set_registered_model_alias(self, _name: str, alias: str, version: str):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, _name: str, alias: str):
        self.aliases.pop(alias)

    def set_model_version_tag(
        self, _name: str, version: str, key: str, value: str
    ) -> None:
        self.tags[(str(version), key)] = value

    def get_model_version(self, _name: str, version: str):
        if str(version) not in self.versions:
            raise MlflowException("missing version")
        return self.versions[str(version)]


def _config() -> MLflowTrackingConfig:
    return MLflowTrackingConfig(
        tracking_uri="sqlite:///unused.db",
        experiment_name="test",
        registered_model_name="stable-model",
    )


def _report(path: Path, *, approved: bool) -> Path:
    gates = {
        "pr_auc": {"passed": approved},
        "recall": {"passed": approved},
        "artifact": {"passed": approved},
        "inference": {"passed": approved},
    }
    path.write_text(
        json.dumps(
            {
                "registered_model_name": "stable-model",
                "champion": {"version": "1"},
                "challenger": {"version": "2"},
                "gates": gates,
                "approved_for_promotion": approved,
                "evaluation_run_id": "evaluation-1",
            }
        ),
        encoding="utf-8",
    )
    return path


def _context(version: str = "2", model: object | None = None) -> RegisteredModelContext:
    return RegisteredModelContext(
        model=model or SimpleNamespace(predict_proba=lambda frame: np.zeros((len(frame), 2))),
        model_name="stable-model",
        version=version,
        run_id=f"run-{version}",
        threshold=0.5,
        dataset_version="dataset-1",
        prediction_horizon=30,
        features=("cycle", "sensor_01"),
        model_version=f"model-{version}",
    )


def test_promotion_rules_approve_only_when_every_gate_passes() -> None:
    rules = PromotionRules(0.01, 0.02)

    approved = rules.evaluate(
        champion_pr_auc=0.60,
        challenger_pr_auc=0.62,
        champion_recall=0.70,
        challenger_recall=0.69,
        artifact_loaded=True,
        inference_smoke_passed=True,
    )
    rejected = rules.evaluate(
        champion_pr_auc=0.60,
        challenger_pr_auc=0.605,
        champion_recall=0.70,
        challenger_recall=0.60,
        artifact_loaded=True,
        inference_smoke_passed=True,
    )

    assert all(gate["passed"] for gate in approved.values())
    assert not rejected["minimum_pr_auc_improvement"]["passed"]
    assert not rejected["recall_tolerance"]["passed"]


def test_missing_champion_bootstraps_only_approved_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    client.aliases.pop("champion")
    monkeypatch.setattr(governance, "MlflowClient", lambda **_: client)

    selected = governance.ensure_initial_champion(_config())

    assert selected == "1"
    assert client.aliases["champion"] == "1"
    assert client.tags[("1", "promotion_status")] == "initial_champion"


def test_promotion_moves_alias_and_preserves_previous_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient()
    monkeypatch.setattr(governance, "MlflowClient", lambda **_: client)
    monkeypatch.setattr(governance, "load_registered_model_context", lambda *_, **__: _context())

    promoted = governance.promote_challenger(
        _report(tmp_path / "report.json", approved=True), _config()
    )

    assert promoted == "2"
    assert client.aliases == {"champion": "2"}
    assert "1" in client.versions
    assert client.tags[("1", "promotion_status")] == "previous_champion"


def test_failed_gates_reject_promotion_without_moving_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient()
    monkeypatch.setattr(governance, "MlflowClient", lambda **_: client)

    with pytest.raises(PromotionRejectedError):
        governance.promote_challenger(
            _report(tmp_path / "report.json", approved=False), _config()
        )

    assert client.aliases["champion"] == "1"


def test_explicit_rejection_records_reason_and_keeps_champion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient()
    monkeypatch.setattr(governance, "MlflowClient", lambda **_: client)

    rejected = governance.reject_challenger(
        "PR-AUC gate failed", _report(tmp_path / "report.json", approved=False), _config()
    )

    assert rejected == "2"
    assert client.aliases == {"champion": "1"}
    assert client.tags[("2", "rejection_reason")] == "PR-AUC gate failed"


def test_rollback_moves_only_champion_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    client.aliases = {"champion": "2"}
    monkeypatch.setattr(governance, "MlflowClient", lambda **_: client)
    monkeypatch.setattr(
        governance,
        "load_registered_model_context",
        lambda *_, **__: _context(version="1"),
    )

    rolled_back = governance.rollback_champion("1", _config())

    assert rolled_back == "1"
    assert client.aliases["champion"] == "1"
    assert set(client.versions) == {"1", "2"}


def test_inference_smoke_checks_probability_compatibility() -> None:
    training = pd.DataFrame(
        {"cycle": [1, 2, 3, 4], "sensor_01": [0.1, 0.2, 0.8, 0.9]}
    )
    model = build_model_pipeline(LogisticRegression(solver="liblinear"))
    model.fit(training, pd.Series([0, 0, 1, 1]))
    context = _context(model=model)

    assert governance._smoke_inference(context, training)
    assert not governance._smoke_inference(context, training.drop(columns="sensor_01"))


def test_invalid_rules_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMOTION_MIN_PR_AUC_IMPROVEMENT", "-0.1")

    with pytest.raises(ModelGovernanceError):
        PromotionRules.from_env()
