"""Transactional replay state and prediction persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

replay_state = Table(
    "replay_state",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("dataset_version", String(128), nullable=False),
    Column("status", String(16), nullable=False),
    Column("cursor", Integer, nullable=False),
    Column("logical_cycle", Integer, nullable=False),
    Column("speed", Float, nullable=False),
    Column("batch_size", Integer, nullable=False),
    Column("total_events", Integer, nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

predictions = Table(
    "replay_predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("dataset_version", String(128), nullable=False),
    Column("asset_id", String(128), nullable=False),
    Column("cycle", Integer, nullable=False),
    Column("logical_prediction_time", DateTime(timezone=True), nullable=False),
    Column("failure_probability", Float, nullable=False),
    Column("decision", Integer, nullable=False),
    Column("prediction_horizon", Integer, nullable=False),
    Column("mlflow_model_version", String(128), nullable=False),
    Column("mlflow_run_id", String(128), nullable=False),
    Column("ground_truth_status", String(16), nullable=False),
    Column("ground_truth_label", Integer, nullable=True),
    Column("matured_at", DateTime(timezone=True), nullable=True),
    UniqueConstraint("dataset_version", "asset_id", "cycle"),
)

asset_metadata = Table(
    "asset_business_metadata",
    metadata,
    Column("dataset_version", String(128), primary_key=True),
    Column("asset_id", String(128), primary_key=True),
    Column("criticality", String(16), nullable=False),
    Column("downtime_cost_per_hour", Float, nullable=False),
    Column("maintenance_cost", Float, nullable=False),
    Column("location", String(128), nullable=False),
    Column("source", String(16), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

maintenance_plans = Table(
    "maintenance_plans",
    metadata,
    Column("plan_id", String(36), primary_key=True),
    Column("dataset_version", String(128), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("configuration_json", Text, nullable=False),
    Column("missing_prediction_count", Integer, nullable=False),
)

maintenance_plan_items = Table(
    "maintenance_plan_items",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("plan_id", String(36), nullable=False),
    Column("rank", Integer, nullable=False),
    Column("asset_id", String(128), nullable=False),
    Column("latest_cycle", Integer, nullable=False),
    Column("failure_probability", Float, nullable=False),
    Column("priority_score", Float, nullable=False),
    Column("priority_level", String(16), nullable=False),
    Column("criticality", String(16), nullable=False),
    Column("downtime_cost_per_hour", Float, nullable=False),
    Column("maintenance_cost", Float, nullable=False),
    Column("location", String(128), nullable=False),
    Column("recommended_action", String(32), nullable=False),
    Column("model_version", String(128), nullable=False),
    Column("model_run_id", String(128), nullable=False),
    Column("explanation", Text, nullable=False),
    UniqueConstraint("plan_id", "rank"),
    UniqueConstraint("plan_id", "asset_id"),
)


@dataclass(frozen=True)
class ReplayState:
    dataset_version: str
    status: str
    cursor: int
    logical_cycle: int
    speed: float
    batch_size: int
    total_events: int
    updated_at: datetime


@dataclass(frozen=True)
class StoredPrediction:
    dataset_version: str
    asset_id: str
    cycle: int
    logical_prediction_time: datetime
    failure_probability: float
    decision: int
    prediction_horizon: int
    mlflow_model_version: str
    mlflow_run_id: str
    ground_truth_status: str = "pending"
    ground_truth_label: int | None = None
    matured_at: datetime | None = None


class ReplayRepository:
    def __init__(self, database_url: str | None = None, engine: Engine | None = None):
        self.engine = engine or create_engine(str(database_url), pool_pre_ping=True)

    def create_schema(self) -> None:
        metadata.create_all(self.engine)

    def initialize(
        self, dataset_version: str, total_events: int, speed: float, batch_size: int
    ) -> ReplayState:
        now = datetime.now(timezone.utc)
        with self.engine.begin() as connection:
            row = connection.execute(select(replay_state).where(replay_state.c.id == 1)).mappings().first()
            if row is None:
                connection.execute(
                    insert(replay_state).values(
                        id=1,
                        dataset_version=dataset_version,
                        status="idle",
                        cursor=0,
                        logical_cycle=0,
                        speed=speed,
                        batch_size=batch_size,
                        total_events=total_events,
                        updated_at=now,
                    )
                )
            elif row["dataset_version"] != dataset_version:
                raise RuntimeError(
                    "persisted replay dataset differs from the champion dataset"
                )
        return self.get_state()

    def get_state(self) -> ReplayState:
        with self.engine.connect() as connection:
            row = connection.execute(select(replay_state).where(replay_state.c.id == 1)).mappings().one()
        return ReplayState(**{field: row[field] for field in ReplayState.__dataclass_fields__})

    def set_control(
        self, status: str, speed: float | None = None, batch_size: int | None = None
    ) -> ReplayState:
        values: dict[str, object] = {
            "status": status,
            "updated_at": datetime.now(timezone.utc),
        }
        if speed is not None:
            values["speed"] = speed
        if batch_size is not None:
            values["batch_size"] = batch_size
        with self.engine.begin() as connection:
            connection.execute(update(replay_state).where(replay_state.c.id == 1).values(**values))
        return self.get_state()

    def reset(self) -> ReplayState:
        with self.engine.begin() as connection:
            state = connection.execute(select(replay_state).where(replay_state.c.id == 1)).mappings().one()
            connection.execute(delete(predictions).where(predictions.c.dataset_version == state["dataset_version"]))
            connection.execute(
                update(replay_state)
                .where(replay_state.c.id == 1)
                .values(
                    status="idle",
                    cursor=0,
                    logical_cycle=0,
                    updated_at=datetime.now(timezone.utc),
                )
            )
        return self.get_state()

    def persist_batch(
        self, rows: list[StoredPrediction], cursor: int, logical_cycle: int
    ) -> ReplayState:
        with self.engine.begin() as connection:
            for row in rows:
                exists = connection.execute(
                    select(predictions.c.id).where(
                        predictions.c.dataset_version == row.dataset_version,
                        predictions.c.asset_id == row.asset_id,
                        predictions.c.cycle == row.cycle,
                    )
                ).first()
                if exists is None:
                    connection.execute(insert(predictions).values(**asdict(row)))
            connection.execute(
                update(replay_state)
                .where(replay_state.c.id == 1)
                .values(
                    cursor=cursor,
                    logical_cycle=logical_cycle,
                    updated_at=datetime.now(timezone.utc),
                )
            )
        return self.get_state()

    def mature(
        self, labels: list[tuple[str, int, int]], matured_at: datetime
    ) -> int:
        changed = 0
        dataset_version = self.get_state().dataset_version
        with self.engine.begin() as connection:
            for asset_id, cycle, label in labels:
                result = connection.execute(
                    update(predictions)
                    .where(
                        predictions.c.dataset_version
                        == dataset_version,
                        predictions.c.asset_id == asset_id,
                        predictions.c.cycle == cycle,
                        predictions.c.ground_truth_status == "pending",
                    )
                    .values(
                        ground_truth_status="matured",
                        ground_truth_label=label,
                        matured_at=matured_at,
                    )
                )
                changed += result.rowcount
        return changed

    def pending_keys(self) -> list[tuple[str, int]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(predictions.c.asset_id, predictions.c.cycle).where(
                    predictions.c.ground_truth_status == "pending"
                )
            ).all()
        return [(str(row.asset_id), int(row.cycle)) for row in rows]

    def label_counts(self) -> dict[str, int]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(predictions.c.ground_truth_status, func.count())
                .group_by(predictions.c.ground_truth_status)
            ).all()
        counts = {"pending": 0, "matured": 0}
        counts.update({str(status): int(count) for status, count in rows})
        return counts

    def recent(self, limit: int = 20) -> list[dict[str, object]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(predictions)
                .order_by(predictions.c.id.desc())
                .limit(limit)
            ).mappings().all()
        return [dict(row) for row in rows]

    def matured_values(self) -> list[tuple[int, int, float]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(
                    predictions.c.ground_truth_label,
                    predictions.c.decision,
                    predictions.c.failure_probability,
                ).where(predictions.c.ground_truth_status == "matured")
            ).all()
        return [(int(label), int(decision), float(probability)) for label, decision, probability in rows]

    def ensure_asset_metadata(self, rows: list[dict[str, object]]) -> None:
        """Insert deterministic defaults without replacing manual metadata."""
        with self.engine.begin() as connection:
            for row in rows:
                exists = connection.execute(
                    select(asset_metadata.c.asset_id).where(
                        asset_metadata.c.dataset_version == row["dataset_version"],
                        asset_metadata.c.asset_id == row["asset_id"],
                    )
                ).first()
                if exists is None:
                    connection.execute(insert(asset_metadata).values(**row))

    def upsert_asset_metadata(self, row: dict[str, object]) -> None:
        """Replace one asset's business context, including generated defaults."""
        with self.engine.begin() as connection:
            condition = (
                (asset_metadata.c.dataset_version == row["dataset_version"])
                & (asset_metadata.c.asset_id == row["asset_id"])
            )
            if connection.execute(select(asset_metadata.c.asset_id).where(condition)).first():
                connection.execute(update(asset_metadata).where(condition).values(**row))
            else:
                connection.execute(insert(asset_metadata).values(**row))

    def get_asset_metadata(self, dataset_version: str) -> list[dict[str, object]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(asset_metadata)
                .where(asset_metadata.c.dataset_version == dataset_version)
                .order_by(asset_metadata.c.asset_id)
            ).mappings().all()
        return [dict(row) for row in rows]

    def latest_predictions(self, dataset_version: str) -> list[dict[str, object]]:
        """Return exactly one highest-cycle prediction per asset."""
        with self.engine.connect() as connection:
            rows = connection.execute(
                select(predictions)
                .where(predictions.c.dataset_version == dataset_version)
                .order_by(
                    predictions.c.asset_id,
                    predictions.c.cycle.desc(),
                    predictions.c.id.desc(),
                )
            ).mappings().all()
        latest: dict[str, dict[str, object]] = {}
        for row in rows:
            latest.setdefault(str(row["asset_id"]), dict(row))
        return list(latest.values())

    def save_maintenance_plan(self, plan: dict[str, object]) -> None:
        import json

        with self.engine.begin() as connection:
            connection.execute(
                insert(maintenance_plans).values(
                    plan_id=plan["plan_id"],
                    dataset_version=plan["dataset_version"],
                    created_at=plan["created_at"],
                    configuration_json=json.dumps(plan["configuration"], sort_keys=True),
                    missing_prediction_count=plan["missing_prediction_count"],
                )
            )
            for item in plan["items"]:
                connection.execute(
                    insert(maintenance_plan_items).values(
                        plan_id=plan["plan_id"],
                        **item,
                    )
                )

    def latest_maintenance_plan(self) -> dict[str, object] | None:
        import json

        with self.engine.connect() as connection:
            plan = connection.execute(
                select(maintenance_plans)
                .order_by(maintenance_plans.c.created_at.desc())
                .limit(1)
            ).mappings().first()
            if plan is None:
                return None
            items = connection.execute(
                select(maintenance_plan_items)
                .where(maintenance_plan_items.c.plan_id == plan["plan_id"])
                .order_by(maintenance_plan_items.c.rank)
            ).mappings().all()
        return {
            "plan_id": plan["plan_id"],
            "dataset_version": plan["dataset_version"],
            "created_at": plan["created_at"],
            "configuration": json.loads(plan["configuration_json"]),
            "missing_prediction_count": plan["missing_prediction_count"],
            "items": [
                {key: value for key, value in dict(item).items() if key not in {"id", "plan_id"}}
                for item in items
            ],
        }
