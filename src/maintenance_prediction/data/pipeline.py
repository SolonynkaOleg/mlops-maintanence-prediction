"""Reproducible asset-level dataset preparation for C-MAPSS FD001."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from maintenance_prediction.data.cmapss import (
    REQUIRED_FILES,
    TELEMETRY_COLUMNS,
    CmapssDataError,
    Downloader,
    _download,
    ensure_raw_data,
    read_telemetry,
)

SPLIT_NAMES = ("train", "validation", "test", "simulation")
DEFAULT_SPLIT_RATIOS = {
    "train": 0.60,
    "validation": 0.15,
    "test": 0.15,
    "simulation": 0.10,
}
DEFAULT_RANDOM_SEED = 42
DATASET_FORMAT_VERSION = 1
REQUIRED_DATASET_COLUMNS = (*TELEMETRY_COLUMNS, "source_split", "asset_id")
PIPELINE_OUTPUT_COLUMNS = (
    *REQUIRED_DATASET_COLUMNS,
    "rul",
    "failure_within_horizon",
)


def validate_dataset(frame: pd.DataFrame) -> None:
    """Validate the record-level contract required by the preparation pipeline."""
    missing_columns = [
        column for column in REQUIRED_DATASET_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise CmapssDataError(
            "dataset is missing required column(s): " + ", ".join(missing_columns)
        )
    if frame.empty:
        raise CmapssDataError("dataset must contain at least one record")
    if frame.loc[:, REQUIRED_DATASET_COLUMNS].isna().any().any():
        raise CmapssDataError("dataset contains null values in required columns")
    if (frame["asset_id"].astype(str).str.strip() == "").any():
        raise CmapssDataError("asset_id must not be empty")

    cycles = frame["cycle"]
    if not pd.api.types.is_numeric_dtype(cycles):
        raise CmapssDataError("cycle must contain positive integers")
    if ((cycles % 1) != 0).any() or (cycles <= 0).any():
        raise CmapssDataError("cycle must contain positive integers")
    if frame.duplicated(["asset_id", "cycle"]).any():
        raise CmapssDataError("duplicate (asset_id, cycle) records found")
    cycle_changes = frame.groupby("asset_id", sort=False)["cycle"].diff()
    if (cycle_changes.dropna() <= 0).any():
        raise CmapssDataError(
            "cycles must be strictly increasing in original order for every asset"
        )


def add_rul_and_failure_label(
    frame: pd.DataFrame, horizon: int = 30
) -> pd.DataFrame:
    """Calculate observed RUL and whether failure is within the configured horizon."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise CmapssDataError("prediction horizon must be a positive integer")
    validate_dataset(frame)

    labelled = frame.copy()
    maximum_cycles = labelled.groupby("asset_id")["cycle"].transform("max")
    labelled["rul"] = (maximum_cycles - labelled["cycle"]).astype("int64")
    labelled["failure_within_horizon"] = (
        labelled["rul"] <= horizon
    ).astype("int8")
    return labelled.loc[:, PIPELINE_OUTPUT_COLUMNS]


def validate_split_ratios(ratios: Mapping[str, float]) -> dict[str, float]:
    """Return split configuration after strict validation."""
    if set(ratios) != set(SPLIT_NAMES):
        raise CmapssDataError(
            "split ratios must define train, validation, test, and simulation"
        )
    validated: dict[str, float] = {}
    for name in SPLIT_NAMES:
        value = ratios[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise CmapssDataError(f"{name} split ratio must be a positive number")
        validated[name] = float(value)
    if not math.isclose(sum(validated.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise CmapssDataError("split ratios must sum to 1.0")
    return validated


def _split_counts(asset_count: int, ratios: Mapping[str, float]) -> dict[str, int]:
    if asset_count < len(SPLIT_NAMES):
        raise CmapssDataError(
            f"at least {len(SPLIT_NAMES)} assets are required to create all splits"
        )

    exact = {name: asset_count * ratios[name] for name in SPLIT_NAMES}
    counts = {name: math.floor(exact[name]) for name in SPLIT_NAMES}
    remaining = asset_count - sum(counts.values())
    order = sorted(
        SPLIT_NAMES,
        key=lambda name: (-(exact[name] - counts[name]), SPLIT_NAMES.index(name)),
    )
    for name in order[:remaining]:
        counts[name] += 1

    for empty_name in (name for name in SPLIT_NAMES if counts[name] == 0):
        donor = max(SPLIT_NAMES, key=lambda name: counts[name])
        counts[donor] -= 1
        counts[empty_name] += 1
    return counts


def split_by_asset(
    frame: pd.DataFrame,
    ratios: Mapping[str, float] = DEFAULT_SPLIT_RATIOS,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, pd.DataFrame]:
    """Deterministically assign complete assets to isolated dataset splits."""
    validate_dataset(frame)
    validated_ratios = validate_split_ratios(ratios)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise CmapssDataError("random seed must be an integer")

    asset_ids = sorted(frame["asset_id"].astype(str).unique().tolist())
    random.Random(seed).shuffle(asset_ids)
    counts = _split_counts(len(asset_ids), validated_ratios)

    splits: dict[str, pd.DataFrame] = {}
    start = 0
    for name in SPLIT_NAMES:
        assigned = set(asset_ids[start : start + counts[name]])
        start += counts[name]
        split = frame[frame["asset_id"].isin(assigned)].copy()
        splits[name] = split.sort_values(
            ["asset_id", "cycle"], kind="stable"
        ).reset_index(drop=True)
    return splits


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_checksums(raw_dir: Path) -> tuple[str, dict[str, str]]:
    """Calculate individual and deterministic aggregate checksums for raw sources."""
    checksums = {
        name: _file_sha256(raw_dir / name) for name in sorted(REQUIRED_FILES)
    }
    aggregate = hashlib.sha256()
    for name, checksum in checksums.items():
        aggregate.update(name.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(bytes.fromhex(checksum))
    return aggregate.hexdigest(), checksums


def compute_dataset_version(
    source_checksum: str,
    horizon: int,
    split_ratios: Mapping[str, float],
    seed: int,
) -> str:
    """Build a stable version from immutable sources and preparation configuration."""
    ratios = validate_split_ratios(split_ratios)
    payload = {
        "format_version": DATASET_FORMAT_VERSION,
        "source_checksum": source_checksum,
        "horizon": horizon,
        "split_ratios": {name: ratios[name] for name in SPLIT_NAMES},
        "random_seed": seed,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


def _write_parquet(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        frame.to_parquet(temporary_path, index=False, engine="pyarrow")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_json(payload: dict[str, object], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        json.dump(payload, temporary, indent=2, sort_keys=True)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    try:
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def build_manifest(
    splits: Mapping[str, pd.DataFrame],
    raw_dir: Path,
    horizon: int,
    ratios: Mapping[str, float],
    seed: int,
    downloaded: bool,
) -> dict[str, object]:
    aggregate_checksum, file_checksums = source_checksums(raw_dir)
    first_split = splits[SPLIT_NAMES[0]]
    return {
        "configuration": {
            "horizon": horizon,
            "random_seed": seed,
            "split_ratios": {name: ratios[name] for name in SPLIT_NAMES},
        },
        "source_action": "downloaded" if downloaded else "reused",
        "dataset_version": compute_dataset_version(
            aggregate_checksum, horizon, ratios, seed
        ),
        "source_checksum": aggregate_checksum,
        "source_file_checksums": file_checksums,
        "schema": [
            {"name": column, "dtype": str(first_split[column].dtype)}
            for column in first_split.columns
        ],
        "asset_ids": {
            name: sorted(splits[name]["asset_id"].unique().tolist())
            for name in SPLIT_NAMES
        },
        "row_counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "class_distribution": {
            name: {
                str(label): int(
                    (splits[name]["failure_within_horizon"] == label).sum()
                )
                for label in (0, 1)
            }
            for name in SPLIT_NAMES
        },
    }


def prepare_dataset(
    raw_dir: Path,
    processed_dir: Path,
    horizon: int = 30,
    split_ratios: Mapping[str, float] = DEFAULT_SPLIT_RATIOS,
    seed: int = DEFAULT_RANDOM_SEED,
    downloader: Downloader = _download,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Acquire FD001 and create reproducible asset-level Parquet splits."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise CmapssDataError("prediction horizon must be a positive integer")
    ratios = validate_split_ratios(split_ratios)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise CmapssDataError("random seed must be an integer")

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    downloaded = ensure_raw_data(raw_dir, downloader)
    combined = pd.concat(
        [
            read_telemetry(raw_dir / "train_FD001.txt", "train"),
            read_telemetry(raw_dir / "test_FD001.txt", "test"),
        ],
        ignore_index=True,
    )
    labelled = add_rul_and_failure_label(combined, horizon)
    splits = split_by_asset(labelled, ratios, seed)

    for name in SPLIT_NAMES:
        _write_parquet(splits[name], processed_dir / f"{name}.parquet")
    manifest = build_manifest(splits, raw_dir, horizon, ratios, seed, downloaded)
    _write_json(manifest, processed_dir / "manifest.json")

    print(f"FD001 raw data: {manifest['source_action']}")
    print(f"Source checksum: {manifest['source_checksum']}")
    asset_ids = manifest["asset_ids"]
    row_counts = manifest["row_counts"]
    distributions = manifest["class_distribution"]
    assert isinstance(asset_ids, dict)
    assert isinstance(row_counts, dict)
    assert isinstance(distributions, dict)
    for name in SPLIT_NAMES:
        print(
            f"{name}: {processed_dir / f'{name}.parquet'} | "
            f"{len(asset_ids[name])} assets, {row_counts[name]} rows, "
            f"classes {distributions[name]}"
        )
    print(f"Manifest: {processed_dir / 'manifest.json'}")
    return splits, manifest
