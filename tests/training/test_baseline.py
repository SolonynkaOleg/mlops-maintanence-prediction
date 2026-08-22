from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from maintenance_prediction.training.baseline import (
    TARGET_COLUMN,
    build_model_pipeline,
    load_training_splits,
    select_feature_columns,
    train_baseline,
)


def _split_frame(split_name: str, asset_count: int = 4) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    split_offset = {"train": 0.0, "validation": 0.2, "test": -0.2}[split_name]
    for asset_number in range(1, asset_count + 1):
        maximum_cycle = 8 + asset_number
        for cycle in range(1, maximum_cycle + 1):
            rul = maximum_cycle - cycle
            rows.append(
                {
                    "unit_id": asset_number,
                    "cycle": cycle,
                    "operational_setting_1": cycle / maximum_cycle,
                    "sensor_01": cycle + asset_number + split_offset,
                    "sensor_02": 7.0,
                    "sensor_03": np.nan if cycle == 2 else float(rul),
                    "source_split": "train",
                    "asset_id": f"{split_name}:{asset_number:03d}",
                    "rul": rul,
                    TARGET_COLUMN: int(rul <= 2),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def prepared_dir(tmp_path: Path) -> Path:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    frames = {name: _split_frame(name) for name in ("train", "validation", "test")}
    for name, frame in frames.items():
        frame.to_parquet(processed_dir / f"{name}.parquet", index=False)

    # A deliberately invalid file proves that training never opens the simulation split.
    (processed_dir / "simulation.parquet").write_bytes(b"must remain unused")
    manifest = {
        "source_checksum": "a" * 64,
        "configuration": {"horizon": 2},
        "asset_ids": {
            **{
                name: sorted(frame["asset_id"].unique().tolist())
                for name, frame in frames.items()
            },
            "simulation": ["simulation:001"],
        },
        "row_counts": {
            **{name: len(frame) for name, frame in frames.items()},
            "simulation": 1,
        },
    }
    (processed_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return processed_dir


def test_feature_selection_prevents_identifier_and_target_leakage() -> None:
    frame = _split_frame("train").assign(
        dataset_split="train",
        target_copy=0,
        rul_bucket=1,
        failure_next_cycle=0,
        machine_id=123,
    )

    features = select_feature_columns(frame)

    assert features == [
        "cycle",
        "operational_setting_1",
        "sensor_01",
        "sensor_02",
        "sensor_03",
    ]
    assert not any(
        token in feature.lower()
        for feature in features
        for token in ("rul", "target", "failure", "split", "_id")
    )


def test_preprocessing_handles_missing_and_constant_features() -> None:
    frame = _split_frame("train")
    features = select_feature_columns(frame)
    model = build_model_pipeline(
        LogisticRegression(class_weight="balanced", solver="liblinear", random_state=42)
    )

    model.fit(frame[features], frame[TARGET_COLUMN])
    transformed = model[:-1].transform(frame[features])

    assert transformed.shape[1] == len(features) - 1
    assert np.isfinite(transformed).all()
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-10)


def test_training_is_deterministic_and_simulation_is_unused(
    prepared_dir: Path, tmp_path: Path
) -> None:
    splits, _ = load_training_splits(prepared_dir)
    assert set(splits) == {"train", "validation", "test"}

    _, first = train_baseline(
        prepared_dir, tmp_path / "first", seed=19, model_version="baseline-test"
    )
    _, second = train_baseline(
        prepared_dir, tmp_path / "second", seed=19, model_version="baseline-test"
    )

    assert first["threshold_selection"] == second["threshold_selection"]
    assert first["evaluation_metrics"] == second["evaluation_metrics"]
    assert "simulation" not in json.dumps(first).lower()


def test_saved_artifact_loads_as_complete_fitted_pipeline(
    prepared_dir: Path, tmp_path: Path
) -> None:
    artifacts_dir = tmp_path / "models"
    _, metadata = train_baseline(
        prepared_dir, artifacts_dir, seed=42, model_version="baseline-load-test"
    )

    artifact_path = artifacts_dir / "baseline-load-test.joblib"
    metadata_path = artifacts_dir / "baseline-load-test.metadata.json"
    loaded = joblib.load(artifact_path)
    test_frame = pd.read_parquet(prepared_dir / "test.parquet")
    probabilities = loaded.predict_proba(test_frame[metadata["feature_list"]])[:, 1]

    assert isinstance(loaded, Pipeline)
    assert loaded.named_steps.keys() == {
        "imputer",
        "constant_filter",
        "scaler",
        "classifier",
    }
    assert len(probabilities) == len(test_frame)
    assert np.isfinite(probabilities).all()
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == metadata
