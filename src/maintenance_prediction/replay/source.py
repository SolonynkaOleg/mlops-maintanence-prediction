"""Simulation source loading and the telemetry/ground-truth isolation boundary."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Mapping

import pandas as pd

from maintenance_prediction.storage.s3 import S3ObjectStore, processed_object_key

HIDDEN_COLUMNS = {
    "asset_id",
    "unit_id",
    "source_split",
    "rul",
    "failure_within_horizon",
}


class ReplayDataError(RuntimeError):
    """Raised when simulation data cannot safely drive replay."""


@dataclass(frozen=True)
class TelemetryEvent:
    asset_id: str
    cycle: int
    features: Mapping[str, float | int | None]


@dataclass(frozen=True)
class GroundTruthEvent:
    label: int
    mature_cycle: int


@dataclass(frozen=True)
class ReplayDataset:
    dataset_version: str
    horizon: int
    events: tuple[TelemetryEvent, ...]
    ground_truth: Mapping[tuple[str, int], GroundTruthEvent]


def resolve_replay_dataset_version(
    store: S3ObjectStore,
    requested_version: str | None,
    champion_dataset_version: str,
) -> str:
    """Resolve an explicit, champion-matching, or sole stored simulation version."""
    if requested_version:
        return requested_version
    champion_key = processed_object_key(
        champion_dataset_version, "simulation.parquet"
    )
    if store.head(champion_key) is not None:
        return champion_dataset_version
    suffix = "/simulation.parquet"
    candidates = sorted(
        key.removeprefix("processed/").removesuffix(suffix)
        for key in store.list_keys("processed/")
        if key.endswith(suffix) and key.count("/") == 2
    )
    if len(candidates) == 1:
        return candidates[0]
    raise ReplayDataError(
        "set REPLAY_DATASET_VERSION because no unique stored simulation was found"
    )


def split_visible_and_hidden_data(
    frame: pd.DataFrame,
    dataset_version: str,
    features: list[str],
    horizon: int,
) -> ReplayDataset:
    """Create safe inference events and a separate delayed-label ledger."""
    required = {*features, "asset_id", "cycle", "rul", "failure_within_horizon"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ReplayDataError("simulation split is missing: " + ", ".join(missing))
    forbidden_features = sorted(set(features) & HIDDEN_COLUMNS)
    if forbidden_features:
        raise ReplayDataError(
            "inference feature contract contains hidden fields: "
            + ", ".join(forbidden_features)
        )
    if frame.duplicated(["asset_id", "cycle"]).any():
        raise ReplayDataError("simulation contains duplicate asset-cycle records")

    ordered = frame.sort_values(["cycle", "asset_id"], kind="stable")
    events: list[TelemetryEvent] = []
    truth: dict[tuple[str, int], GroundTruthEvent] = {}
    for row in ordered.to_dict(orient="records"):
        asset_id = str(row["asset_id"])
        cycle = int(row["cycle"])
        rul = int(row["rul"])
        label = int(row["failure_within_horizon"])
        if cycle <= 0 or rul < 0 or label not in (0, 1):
            raise ReplayDataError("simulation ground truth is invalid")
        if label != int(rul <= horizon):
            raise ReplayDataError("simulation label does not match prediction horizon")
        visible: dict[str, float | int | None] = {}
        for feature in features:
            value = row[feature]
            visible[feature] = (
                None
                if pd.isna(value)
                else value.item() if hasattr(value, "item") else value
            )
        events.append(TelemetryEvent(asset_id, cycle, visible))
        truth[(asset_id, cycle)] = GroundTruthEvent(
            label=label,
            mature_cycle=min(cycle + horizon, cycle + rul),
        )
    return ReplayDataset(dataset_version, horizon, tuple(events), truth)


def load_replay_dataset(
    store: S3ObjectStore,
    dataset_version: str,
    features: list[str],
    horizon: int,
) -> ReplayDataset:
    """Load the immutable simulation split and validate it against its manifest."""
    manifest_key = processed_object_key(dataset_version, "manifest.json")
    simulation_key = processed_object_key(dataset_version, "simulation.parquet")
    try:
        manifest = json.loads(store.read_bytes(manifest_key))
        frame = pd.read_parquet(io.BytesIO(store.read_bytes(simulation_key)))
    except Exception as exc:
        raise ReplayDataError("could not load versioned simulation objects") from exc
    if manifest.get("dataset_version") != dataset_version:
        raise ReplayDataError("simulation manifest version does not match champion")
    if manifest.get("row_counts", {}).get("simulation") != len(frame):
        raise ReplayDataError("simulation row count differs from manifest")
    configured_horizon = manifest.get("configuration", {}).get("horizon")
    if configured_horizon != horizon:
        raise ReplayDataError("simulation and champion horizons differ")
    return split_visible_and_hidden_data(frame, dataset_version, features, horizon)
