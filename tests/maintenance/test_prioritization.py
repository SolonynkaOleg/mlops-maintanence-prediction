from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine

from maintenance_prediction.maintenance.prioritization import (
    MaintenancePrioritizer,
    PriorityConfig,
    classify_priority,
    generate_asset_metadata,
)
from maintenance_prediction.replay.repository import ReplayRepository, StoredPrediction

NOW = datetime(2031, 2, 3, 4, 5, tzinfo=timezone.utc)
DATASET = "simulation-v1"


def _repository(tmp_path: Path) -> ReplayRepository:
    repository = ReplayRepository(
        engine=create_engine(f"sqlite:///{tmp_path / 'priority.db'}")
    )
    repository.create_schema()
    repository.initialize(DATASET, total_events=20, speed=1, batch_size=10)
    return repository


def _prediction(asset_id: str, cycle: int, probability: float) -> StoredPrediction:
    return StoredPrediction(
        dataset_version=DATASET,
        asset_id=asset_id,
        cycle=cycle,
        logical_prediction_time=NOW,
        failure_probability=probability,
        decision=int(probability >= 0.5),
        prediction_horizon=30,
        mlflow_model_version="9",
        mlflow_run_id="run-9",
    )


def _business_values(rows: list[dict[str, object]]) -> list[tuple[object, ...]]:
    return [
        (
            row["asset_id"],
            row["criticality"],
            row["downtime_cost_per_hour"],
            row["maintenance_cost"],
            row["location"],
        )
        for row in rows
    ]


def test_generated_metadata_is_deterministic_and_order_independent() -> None:
    first = generate_asset_metadata(DATASET, ["asset-c", "asset-a", "asset-b"], 42)
    second = generate_asset_metadata(DATASET, ["asset-b", "asset-c", "asset-a"], 42)

    assert _business_values(first) == _business_values(second)
    assert len({row["criticality"] for row in first}) >= 2


def test_manual_metadata_survives_default_regeneration(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    prioritizer = MaintenancePrioritizer(
        repository, DATASET, ["asset-a"], now=lambda: NOW
    )
    prioritizer.replace_metadata("asset-a", "critical", 9000, 1200, "Manual Line")

    MaintenancePrioritizer(repository, DATASET, ["asset-a"], now=lambda: NOW)
    stored = repository.get_asset_metadata(DATASET)[0]

    assert stored["source"] == "manual"
    assert stored["criticality"] == "critical"
    assert stored["location"] == "Manual Line"


def test_priority_threshold_boundaries_are_inclusive() -> None:
    config = PriorityConfig()

    assert classify_priority(config.medium_threshold, config) == (
        "medium",
        "inspect soon",
    )
    assert classify_priority(config.high_threshold, config) == (
        "high",
        "inspect soon",
    )
    assert classify_priority(config.critical_threshold, config) == (
        "critical",
        "inspect immediately",
    )


def test_plan_uses_latest_prediction_and_ranks_business_context(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    prioritizer = MaintenancePrioritizer(
        repository, DATASET, ["asset-a", "asset-b", "asset-c"], now=lambda: NOW
    )
    prioritizer.replace_metadata("asset-a", "low", 1000, 500, "Line A")
    prioritizer.replace_metadata("asset-b", "critical", 10000, 2000, "Line B")
    prioritizer.replace_metadata("asset-c", "medium", 5000, 1000, "Line C")
    repository.persist_batch(
        [
            _prediction("asset-a", 1, 0.95),
            _prediction("asset-a", 2, 0.20),
            _prediction("asset-b", 1, 0.70),
        ],
        cursor=3,
        logical_cycle=2,
    )

    plan = prioritizer.create_plan()

    assert [item["asset_id"] for item in plan["items"]] == ["asset-b", "asset-a"]
    assert plan["items"][1]["latest_cycle"] == 2
    assert plan["items"][1]["failure_probability"] == 0.20
    assert plan["missing_prediction_count"] == 1
    assert plan["items"][0]["model_version"] == "9"
    assert "does not identify a failure cause" in plan["items"][0]["explanation"]
    assert repository.latest_maintenance_plan()["plan_id"] == plan["plan_id"]


def test_missing_predictions_produce_empty_audited_plan(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    prioritizer = MaintenancePrioritizer(
        repository, DATASET, ["asset-a", "asset-b"], now=lambda: NOW
    )

    plan = prioritizer.create_plan()

    assert plan["items"] == []
    assert plan["missing_prediction_count"] == 2
    assert repository.latest_maintenance_plan() is not None


def test_ties_have_stable_asset_id_order(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    prioritizer = MaintenancePrioritizer(
        repository, DATASET, ["asset-b", "asset-a"], now=lambda: NOW
    )
    for asset_id in ("asset-a", "asset-b"):
        prioritizer.replace_metadata(asset_id, "high", 5000, 1000, "Line A")
    repository.persist_batch(
        [_prediction("asset-b", 1, 0.5), _prediction("asset-a", 1, 0.5)],
        cursor=2,
        logical_cycle=1,
    )

    first = prioritizer.create_plan()
    second = prioritizer.create_plan()

    assert [item["asset_id"] for item in first["items"]] == ["asset-a", "asset-b"]
    assert [item["asset_id"] for item in second["items"]] == ["asset-a", "asset-b"]
