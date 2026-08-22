"""Idempotent C-MAPSS ingestion tasks orchestrated by Airflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from maintenance_prediction.data.cmapss import (
    REQUIRED_FILES,
    Downloader,
    _download,
    ensure_raw_data,
)
from maintenance_prediction.data.pipeline import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_SPLIT_RATIOS,
    SPLIT_NAMES,
    compute_dataset_version,
    prepare_dataset,
    source_checksums,
    validate_split_ratios,
)
from maintenance_prediction.storage.s3 import (
    S3ObjectStore,
    S3Settings,
    file_sha256,
    processed_object_key,
    raw_object_key,
)

PROCESSED_FILES = (*[f"{name}.parquet" for name in SPLIT_NAMES], "manifest.json")


@dataclass(frozen=True)
class IngestionConfig:
    work_dir: Path
    horizon: int = 30
    split_ratios: dict[str, float] | None = None
    seed: int = DEFAULT_RANDOM_SEED

    def __post_init__(self) -> None:
        ratios = self.split_ratios or DEFAULT_SPLIT_RATIOS
        object.__setattr__(self, "split_ratios", validate_split_ratios(ratios))
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int)
            or self.horizon <= 0
        ):
            raise ValueError("CMAPSS_HORIZON must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("CMAPSS_RANDOM_SEED must be an integer")

    @classmethod
    def from_env(cls) -> "IngestionConfig":
        return cls(
            work_dir=Path(os.getenv("PIPELINE_WORK_DIR", "/opt/airflow/work")),
            horizon=int(os.getenv("CMAPSS_HORIZON", "30")),
            split_ratios={
                "train": float(os.getenv("CMAPSS_TRAIN_RATIO", "0.60")),
                "validation": float(os.getenv("CMAPSS_VALIDATION_RATIO", "0.15")),
                "test": float(os.getenv("CMAPSS_TEST_RATIO", "0.15")),
                "simulation": float(os.getenv("CMAPSS_SIMULATION_RATIO", "0.10")),
            },
            seed=int(os.getenv("CMAPSS_RANDOM_SEED", "42")),
        )


def storage_from_env() -> S3ObjectStore:
    return S3ObjectStore(S3Settings.from_env())


def ingest_source_files(
    config: IngestionConfig,
    store: S3ObjectStore,
    downloader: Downloader = _download,
) -> dict[str, object]:
    """Acquire source data and immutably store it before preparation."""
    raw_dir = config.work_dir / "raw"
    downloaded = ensure_raw_data(raw_dir, downloader)
    source_checksum, file_checksums = source_checksums(raw_dir)
    dataset_version = compute_dataset_version(
        source_checksum,
        config.horizon,
        config.split_ratios or DEFAULT_SPLIT_RATIOS,
        config.seed,
    )
    store.ensure_bucket()

    objects: list[dict[str, object]] = []
    for filename in REQUIRED_FILES:
        key = raw_object_key(dataset_version, filename)
        action = store.put_file_immutable(
            raw_dir / filename, key, file_checksums[filename]
        )
        objects.append(
            {
                **store.validate(key, file_checksums[filename]),
                "action": action,
            }
        )
    return {
        "dataset_version": dataset_version,
        "source_checksum": source_checksum,
        "source_action": "downloaded" if downloaded else "reused",
        "raw_dir": str(raw_dir),
        "objects": objects,
    }


def prepare_versioned_dataset(
    source_result: dict[str, object], config: IngestionConfig
) -> dict[str, object]:
    """Invoke the existing preparation pipeline in a version-specific directory."""
    dataset_version = str(source_result["dataset_version"])
    raw_dir = Path(str(source_result["raw_dir"]))
    processed_dir = config.work_dir / "processed" / dataset_version
    _, manifest = prepare_dataset(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        horizon=config.horizon,
        split_ratios=config.split_ratios or DEFAULT_SPLIT_RATIOS,
        seed=config.seed,
    )
    if manifest["dataset_version"] != dataset_version:
        raise RuntimeError("prepared manifest dataset version does not match raw objects")
    return {
        "dataset_version": dataset_version,
        "processed_dir": str(processed_dir),
    }


def upload_processed_artifacts(
    preparation_result: dict[str, object], store: S3ObjectStore
) -> dict[str, object]:
    """Upload every prepared artifact under its immutable dataset version."""
    dataset_version = str(preparation_result["dataset_version"])
    processed_dir = Path(str(preparation_result["processed_dir"]))
    objects: list[dict[str, object]] = []
    for filename in PROCESSED_FILES:
        local_path = processed_dir / filename
        key = processed_object_key(dataset_version, filename)
        existing = store.head(key)
        if existing is not None:
            stored_checksum = str(existing.get("Metadata", {}).get("sha256", ""))
            if not stored_checksum:
                raise RuntimeError(f"existing processed object has no checksum: {key}")
            objects.append(
                {**store.validate(key, stored_checksum), "action": "reused"}
            )
            continue
        checksum = file_sha256(local_path)
        action = store.put_file_immutable(local_path, key, checksum)
        objects.append({**store.validate(key, checksum), "action": action})
    return {"dataset_version": dataset_version, "objects": objects}


def validate_uploaded_objects(
    source_result: dict[str, object],
    processed_result: dict[str, object],
    store: S3ObjectStore,
) -> dict[str, object]:
    """Read every object back through S3 and record verified SHA-256 checksums."""
    if source_result["dataset_version"] != processed_result["dataset_version"]:
        raise RuntimeError("raw and processed object versions differ")
    verified: list[dict[str, object]] = []
    for record in [*source_result["objects"], *processed_result["objects"]]:
        verified.append(store.validate(str(record["key"]), str(record["sha256"])))
    return {
        "dataset_version": source_result["dataset_version"],
        "bucket": store.settings.bucket,
        "objects": verified,
    }
