"""Explainable prioritization kept separate from ML inference."""

from __future__ import annotations

import hashlib
import math
import os
import random
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable

from maintenance_prediction.replay.repository import ReplayRepository

CRITICALITY_SCORES = {
    "low": 0.0,
    "medium": 1.0 / 3.0,
    "high": 2.0 / 3.0,
    "critical": 1.0,
}
CRITICALITY_LEVELS = tuple(CRITICALITY_SCORES)
LOCATIONS = ("Line A", "Line B", "Line C", "Line D")


@dataclass(frozen=True)
class PriorityConfig:
    probability_weight: float = 0.60
    criticality_weight: float = 0.25
    downtime_weight: float = 0.15
    medium_threshold: float = 0.35
    high_threshold: float = 0.60
    critical_threshold: float = 0.80
    metadata_seed: int = 2025

    def __post_init__(self) -> None:
        weights = (
            self.probability_weight,
            self.criticality_weight,
            self.downtime_weight,
        )
        if any(not 0 <= value <= 1 for value in weights) or not math.isclose(
            sum(weights), 1.0, abs_tol=1e-9
        ):
            raise ValueError("priority weights must be in [0,1] and sum to 1")
        if not (
            0 <= self.medium_threshold
            < self.high_threshold
            < self.critical_threshold
            <= 1
        ):
            raise ValueError("priority thresholds must be strictly increasing")

    @classmethod
    def from_env(cls) -> "PriorityConfig":
        return cls(
            probability_weight=float(os.getenv("PRIORITY_WEIGHT_PROBABILITY", "0.60")),
            criticality_weight=float(os.getenv("PRIORITY_WEIGHT_CRITICALITY", "0.25")),
            downtime_weight=float(os.getenv("PRIORITY_WEIGHT_DOWNTIME", "0.15")),
            medium_threshold=float(os.getenv("PRIORITY_MEDIUM_THRESHOLD", "0.35")),
            high_threshold=float(os.getenv("PRIORITY_HIGH_THRESHOLD", "0.60")),
            critical_threshold=float(os.getenv("PRIORITY_CRITICAL_THRESHOLD", "0.80")),
            metadata_seed=int(os.getenv("PRIORITY_METADATA_SEED", "2025")),
        )


def generate_asset_metadata(
    dataset_version: str, asset_ids: Iterable[str], seed: int
) -> list[dict[str, object]]:
    """Generate stable defaults independently of input ordering."""
    generated: list[dict[str, object]] = []
    for asset_id in sorted(set(asset_ids)):
        digest = hashlib.sha256(f"{seed}:{asset_id}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        generated.append(
            {
                "dataset_version": dataset_version,
                "asset_id": asset_id,
                "criticality": rng.choice(CRITICALITY_LEVELS),
                "downtime_cost_per_hour": float(500 * rng.randint(2, 24)),
                "maintenance_cost": float(250 * rng.randint(2, 32)),
                "location": rng.choice(LOCATIONS),
                "source": "generated",
                "updated_at": datetime.now(timezone.utc),
            }
        )
    return generated


def classify_priority(score: float, config: PriorityConfig) -> tuple[str, str]:
    """Apply inclusive, explainable score boundaries."""
    if score >= config.critical_threshold:
        return "critical", "inspect immediately"
    if score >= config.high_threshold:
        return "high", "inspect soon"
    if score >= config.medium_threshold:
        return "medium", "inspect soon"
    return "low", "monitor"


def _normalized_downtime(metadata: list[dict[str, object]]) -> dict[str, float]:
    logged = {
        str(row["asset_id"]): math.log1p(float(row["downtime_cost_per_hour"]))
        for row in metadata
    }
    if not logged:
        return {}
    minimum, maximum = min(logged.values()), max(logged.values())
    if math.isclose(minimum, maximum):
        return {asset_id: 0.5 for asset_id in logged}
    return {
        asset_id: (value - minimum) / (maximum - minimum)
        for asset_id, value in logged.items()
    }


class MaintenancePrioritizer:
    def __init__(
        self,
        repository: ReplayRepository,
        dataset_version: str,
        asset_ids: Iterable[str],
        config: PriorityConfig | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.repository = repository
        self.dataset_version = dataset_version
        self.asset_ids = tuple(sorted(set(asset_ids)))
        self.config = config or PriorityConfig()
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.repository.ensure_asset_metadata(
            generate_asset_metadata(
                dataset_version, self.asset_ids, self.config.metadata_seed
            )
        )

    def replace_metadata(
        self,
        asset_id: str,
        criticality: str,
        downtime_cost_per_hour: float,
        maintenance_cost: float,
        location: str,
    ) -> dict[str, object]:
        if asset_id not in self.asset_ids:
            raise ValueError("asset is not part of the simulation dataset")
        if criticality not in CRITICALITY_SCORES:
            raise ValueError("invalid criticality level")
        if downtime_cost_per_hour < 0 or maintenance_cost < 0 or not location.strip():
            raise ValueError("asset business metadata is invalid")
        row = {
            "dataset_version": self.dataset_version,
            "asset_id": asset_id,
            "criticality": criticality,
            "downtime_cost_per_hour": float(downtime_cost_per_hour),
            "maintenance_cost": float(maintenance_cost),
            "location": location.strip(),
            "source": "manual",
            "updated_at": self.now(),
        }
        self.repository.upsert_asset_metadata(row)
        return row

    def create_plan(self, limit: int | None = None) -> dict[str, object]:
        if limit is not None and limit <= 0:
            raise ValueError("plan limit must be positive")
        metadata = self.repository.get_asset_metadata(self.dataset_version)
        by_asset = {str(row["asset_id"]): row for row in metadata}
        latest = self.repository.latest_predictions(self.dataset_version)
        downtime_scores = _normalized_downtime(metadata)
        ranked: list[tuple[float, float, float, str, dict[str, object]]] = []
        for prediction in latest:
            asset_id = str(prediction["asset_id"])
            business = by_asset.get(asset_id)
            if business is None:
                continue
            probability = float(prediction["failure_probability"])
            criticality_score = CRITICALITY_SCORES[str(business["criticality"])]
            downtime_score = downtime_scores[asset_id]
            probability_contribution = self.config.probability_weight * probability
            criticality_contribution = self.config.criticality_weight * criticality_score
            downtime_contribution = self.config.downtime_weight * downtime_score
            score = probability_contribution + criticality_contribution + downtime_contribution
            level, action = classify_priority(score, self.config)
            item = {
                "rank": 0,
                "asset_id": asset_id,
                "latest_cycle": int(prediction["cycle"]),
                "failure_probability": probability,
                "priority_score": round(score, 6),
                "priority_level": level,
                "criticality": business["criticality"],
                "downtime_cost_per_hour": float(business["downtime_cost_per_hour"]),
                "maintenance_cost": float(business["maintenance_cost"]),
                "location": business["location"],
                "recommended_action": action,
                "model_version": str(prediction["mlflow_model_version"]),
                "model_run_id": str(prediction["mlflow_run_id"]),
                "explanation": (
                    f"Score {score:.3f}: probability {probability_contribution:.3f}, "
                    f"criticality {criticality_contribution:.3f}, downtime context "
                    f"{downtime_contribution:.3f}. Ranking estimate only; it does not "
                    "identify a failure cause or claim cost savings."
                ),
            }
            ranked.append((score, probability, criticality_score, asset_id, item))

        ranked.sort(key=lambda value: (-value[0], -value[1], -value[2], value[3]))
        items = [value[4] for value in ranked]
        if limit is not None:
            items = items[:limit]
        for rank, item in enumerate(items, start=1):
            item["rank"] = rank

        created_at = self.now()
        configuration = asdict(self.config)
        predicted_assets = {str(row["asset_id"]) for row in latest}
        plan: dict[str, object] = {
            "plan_id": str(uuid.uuid4()),
            "dataset_version": self.dataset_version,
            "created_at": created_at,
            "configuration": configuration,
            "missing_prediction_count": len(set(self.asset_ids) - predicted_assets),
            "items": items,
        }
        self.repository.save_maintenance_plan(plan)
        return plan
