from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from maintenance_prediction.replay.client import (
    ModelContract,
    PredictionResult,
)
from maintenance_prediction.replay.repository import ReplayRepository
from maintenance_prediction.replay.service import ReplayEngine
from maintenance_prediction.replay.source import split_visible_and_hidden_data


class FakeClock:
    def __init__(self) -> None:
        self.value = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def now(self) -> datetime:
        return self.value

    def advance(self, seconds: int = 1) -> None:
        self.value += timedelta(seconds=seconds)


class FakePredictionClient:
    def __init__(self, dataset_version: str, horizon: int = 2) -> None:
        self.contract = ModelContract(dataset_version, horizon, ("cycle", "sensor_01"))
        self.calls: list[list[dict[str, object]]] = []

    def model_contract(self) -> ModelContract:
        return self.contract

    def predict(self, events):
        self.calls.append([dict(event.features) for event in events])
        return [
            PredictionResult(
                probability=min(0.99, event.cycle / 4),
                decision=int(event.cycle >= 3),
                horizon=self.contract.horizon,
                mlflow_model_version="7",
                mlflow_run_id="run-7",
            )
            for event in events
        ]


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"asset_id": "asset-a", "cycle": 3, "sensor_01": 0.3, "rul": 1, "failure_within_horizon": 1, "source_split": "train"},
            {"asset_id": "asset-b", "cycle": 1, "sensor_01": 1.1, "rul": 1, "failure_within_horizon": 1, "source_split": "train"},
            {"asset_id": "asset-a", "cycle": 1, "sensor_01": 0.1, "rul": 3, "failure_within_horizon": 0, "source_split": "train"},
            {"asset_id": "asset-a", "cycle": 4, "sensor_01": 0.4, "rul": 0, "failure_within_horizon": 1, "source_split": "train"},
            {"asset_id": "asset-a", "cycle": 2, "sensor_01": 0.2, "rul": 2, "failure_within_horizon": 1, "source_split": "train"},
            {"asset_id": "asset-b", "cycle": 2, "sensor_01": 1.2, "rul": 0, "failure_within_horizon": 1, "source_split": "train"},
        ]
    )


def _engine(tmp_path: Path):
    version = "dataset-v1"
    dataset = split_visible_and_hidden_data(
        _frame(), version, ["cycle", "sensor_01"], horizon=2
    )
    repository = ReplayRepository(
        engine=create_engine(f"sqlite:///{tmp_path / 'replay.db'}")
    )
    client = FakePredictionClient(version)
    clock = FakeClock()
    engine = ReplayEngine(
        dataset, client, repository, clock, default_speed=100, default_batch_size=10
    )
    return engine, client, clock


def test_replay_is_chronological_and_never_batches_a_future_cycle(tmp_path: Path) -> None:
    engine, client, _ = _engine(tmp_path)
    engine.start()

    assert engine.step() == 2
    assert engine.status()["logical_cycle"] == 1
    assert engine.step() == 2
    assert engine.status()["logical_cycle"] == 2

    assert [[row["cycle"] for row in call] for call in client.calls] == [[1, 1], [2, 2]]


def test_pause_resume_and_reset_are_persisted(tmp_path: Path) -> None:
    engine, _, _ = _engine(tmp_path)
    engine.start()
    engine.step()
    cursor = engine.status()["cursor"]

    assert engine.pause().status == "paused"
    assert engine.step() == 0
    assert engine.status()["cursor"] == cursor
    assert engine.resume().status == "running"
    assert engine.step() > 0
    engine.reset()
    engine.reset()

    assert engine.status()["status"] == "idle"
    assert engine.status()["cursor"] == 0
    assert engine.repository.recent() == []


def test_labels_mature_only_after_horizon_or_observable_failure(tmp_path: Path) -> None:
    engine, _, clock = _engine(tmp_path)
    engine.start(batch_size=1)
    engine.step()  # asset-a cycle 1: matures at cycle 3
    assert engine.repository.label_counts() == {"pending": 1, "matured": 0}
    assert engine.metrics() == {"matured_count": 0, "metrics_available": False}

    engine.step()  # asset-b cycle 1: failure observable at cycle 2, still pending
    clock.advance()
    engine.step()  # asset-a cycle 2; asset-b failure is now observable

    counts = engine.repository.label_counts()
    assert counts["matured"] == 1
    assert counts["pending"] == 2
    assert engine.metrics()["matured_count"] == 1


def test_restart_resumes_without_duplicate_predictions(tmp_path: Path) -> None:
    engine, client, clock = _engine(tmp_path)
    engine.start(batch_size=1)
    engine.step()
    first_cursor = engine.status()["cursor"]

    restarted = ReplayEngine(
        engine.dataset,
        client,
        engine.repository,
        clock,
        default_speed=1,
        default_batch_size=99,
    )
    assert restarted.status()["cursor"] == first_cursor
    restarted.start()
    restarted.step()

    records = restarted.repository.recent(20)
    assert len(records) == 2
    assert len({(row["asset_id"], row["cycle"]) for row in records}) == 2


def test_inference_payload_cannot_contain_hidden_or_future_data(tmp_path: Path) -> None:
    engine, client, _ = _engine(tmp_path)
    engine.start()
    engine.step()

    assert client.calls
    assert all(set(payload) == {"cycle", "sensor_01"} for payload in client.calls[0])
    serialized = repr(client.calls[0]).lower()
    assert "asset_id" not in serialized
    assert "rul" not in serialized
    assert "failure" not in serialized
    assert all(payload["cycle"] == 1 for payload in client.calls[0])
