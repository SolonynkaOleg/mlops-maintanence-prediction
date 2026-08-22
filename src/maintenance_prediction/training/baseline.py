"""Train and evaluate the reproducible FD001 classification baseline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "failure_within_horizon"
TRAINING_SPLITS = ("train", "validation", "test")
DEFAULT_MODEL_VERSION = "baseline-v1"

EXACT_EXCLUDED_COLUMNS = {
    "asset_id",
    "unit_id",
    "source_split",
    "dataset_split",
    "rul",
    "target",
    TARGET_COLUMN,
    "terminal_cycle",
}


class BaselineTrainingError(ValueError):
    """Raised when prepared data cannot safely train the baseline."""


def _read_manifest(processed_dir: Path) -> dict[str, object]:
    manifest_path = processed_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BaselineTrainingError(
            f"dataset manifest not found: {manifest_path}; run prepare-data first"
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineTrainingError(f"could not read dataset manifest: {exc}") from exc
    for key in ("source_checksum", "asset_ids", "row_counts"):
        if key not in manifest:
            raise BaselineTrainingError(f"dataset manifest is missing {key!r}")
    return manifest


def _dataset_version(manifest: Mapping[str, object]) -> str:
    declared_version = manifest.get("dataset_version")
    if isinstance(declared_version, str) and declared_version:
        return declared_version
    versioned_content = {
        key: value for key, value in manifest.items() if key != "source_action"
    }
    canonical = json.dumps(
        versioned_content, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _prediction_horizon(manifest: Mapping[str, object]) -> int:
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict):
        raise BaselineTrainingError("dataset manifest has no preparation configuration")
    horizon = configuration.get("horizon")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise BaselineTrainingError("dataset manifest has no valid prediction horizon")
    return horizon


def load_training_splits(
    processed_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Load and verify train/validation/test only; simulation is never opened."""
    processed_dir = Path(processed_dir)
    manifest = _read_manifest(processed_dir)
    manifest_assets = manifest["asset_ids"]
    manifest_rows = manifest["row_counts"]
    if not isinstance(manifest_assets, dict) or not isinstance(manifest_rows, dict):
        raise BaselineTrainingError("dataset manifest split metadata is invalid")

    splits: dict[str, pd.DataFrame] = {}
    for split_name in TRAINING_SPLITS:
        path = processed_dir / f"{split_name}.parquet"
        try:
            frame = pd.read_parquet(path)
        except (OSError, ValueError) as exc:
            raise BaselineTrainingError(f"could not load {split_name} split: {exc}") from exc
        if TARGET_COLUMN not in frame.columns or "asset_id" not in frame.columns:
            raise BaselineTrainingError(
                f"{split_name} split must contain asset_id and {TARGET_COLUMN}"
            )
        expected_rows = manifest_rows.get(split_name)
        if expected_rows != len(frame):
            raise BaselineTrainingError(
                f"{split_name} row count differs from the dataset manifest"
            )
        expected_assets = set(manifest_assets.get(split_name, []))
        actual_assets = set(frame["asset_id"].unique().tolist())
        if actual_assets != expected_assets:
            raise BaselineTrainingError(
                f"{split_name} asset IDs differ from the dataset manifest"
            )
        splits[split_name] = frame

    asset_sets = {name: set(frame["asset_id"]) for name, frame in splits.items()}
    for index, left_name in enumerate(TRAINING_SPLITS):
        for right_name in TRAINING_SPLITS[index + 1 :]:
            if not asset_sets[left_name].isdisjoint(asset_sets[right_name]):
                raise BaselineTrainingError(
                    f"asset leakage found between {left_name} and {right_name}"
                )
    return splits, manifest


def _is_excluded_feature(column: str) -> bool:
    normalized = column.lower()
    if normalized in EXACT_EXCLUDED_COLUMNS:
        return True
    if normalized.endswith("_id") or "split" in normalized:
        return True
    if "rul" in normalized or "target" in normalized:
        return True
    return normalized.startswith("failure_")


def select_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Select numeric model inputs while defensively excluding leakage fields."""
    features = [
        column for column in frame.columns if not _is_excluded_feature(str(column))
    ]
    if not features:
        raise BaselineTrainingError("no model features remain after leakage prevention")
    non_numeric = [
        column
        for column in features
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise BaselineTrainingError(
            "model features must be numeric; invalid column(s): "
            + ", ".join(non_numeric)
        )
    return features


def build_model_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Build the shared preprocessing and classifier pipeline."""
    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("constant_filter", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def select_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    """Choose the probability threshold that maximizes validation F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, 0.0
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    best_index = int(np.argmax(f1_values))
    return float(thresholds[best_index]), float(f1_values[best_index])


def _roc_auc(y_true: pd.Series, probabilities: np.ndarray) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true, probabilities))


def _metric_block(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype("int8")
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": _roc_auc(y_true, probabilities),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "classification_report": classification_report(
            y_true, predictions, labels=[0, 1], output_dict=True, zero_division=0
        ),
        "class_distribution": {
            str(label): int((y_true == label).sum()) for label in (0, 1)
        },
    }


def evaluate_predictions(
    frame: pd.DataFrame, probabilities: np.ndarray, threshold: float
) -> dict[str, object]:
    """Calculate row metrics and macro-averaged per-asset trajectory metrics."""
    y_true = frame[TARGET_COLUMN].astype("int8")
    row_level = _metric_block(y_true, probabilities, threshold)

    per_asset: list[dict[str, object]] = []
    for positions in frame.groupby("asset_id", sort=True).indices.values():
        position_array = np.asarray(positions, dtype=int)
        per_asset.append(
            _metric_block(
                y_true.iloc[position_array], probabilities[position_array], threshold
            )
        )
    scalar_metrics = ("pr_auc", "roc_auc", "precision", "recall", "f1")
    asset_macro: dict[str, object] = {"asset_count": len(per_asset)}
    for metric in scalar_metrics:
        values = [metrics[metric] for metrics in per_asset if metrics[metric] is not None]
        asset_macro[metric] = float(np.mean(values)) if values else None
    asset_macro["mean_positive_rate"] = float(
        np.mean(
            [
                metrics["class_distribution"]["1"]
                / sum(metrics["class_distribution"].values())
                for metrics in per_asset
            ]
        )
    )
    return {"row_level": row_level, "asset_macro": asset_macro}


def _validate_targets(splits: Mapping[str, pd.DataFrame]) -> None:
    for name, frame in splits.items():
        if frame[TARGET_COLUMN].isna().any():
            raise BaselineTrainingError(f"{name} target contains missing values")
        values = set(frame[TARGET_COLUMN].unique().tolist())
        if not values.issubset({0, 1}) or len(values) < 2:
            raise BaselineTrainingError(
                f"{name} target must contain both binary classes 0 and 1"
            )


def _write_joblib(model: Pipeline, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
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


def save_model_artifacts(
    model: Pipeline,
    metadata: dict[str, object],
    artifacts_dir: Path,
    model_version: str,
) -> tuple[Path, Path]:
    """Serialize local model outputs in one place for API and tracking reuse."""
    artifacts_dir = Path(artifacts_dir)
    model_path = artifacts_dir / f"{model_version}.joblib"
    metadata_path = artifacts_dir / f"{model_version}.metadata.json"
    _write_joblib(model, model_path)
    _write_json(metadata, metadata_path)
    return model_path, metadata_path


def train_baseline(
    processed_dir: Path,
    artifacts_dir: Path,
    seed: int = 42,
    model_version: str = DEFAULT_MODEL_VERSION,
    track_with_mlflow: bool = False,
) -> tuple[Pipeline, dict[str, object]]:
    """Train benchmarks, select a validation threshold, and evaluate test once."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise BaselineTrainingError("random seed must be an integer")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_version):
        raise BaselineTrainingError("model version contains unsafe characters")

    splits, manifest = load_training_splits(processed_dir)
    _validate_targets(splits)
    features = select_feature_columns(splits["train"])
    for name in TRAINING_SPLITS[1:]:
        missing = [feature for feature in features if feature not in splits[name].columns]
        if missing:
            raise BaselineTrainingError(
                f"{name} split is missing model feature(s): " + ", ".join(missing)
            )

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]
    dummy = build_model_pipeline(DummyClassifier(strategy="prior"))
    baseline = build_model_pipeline(
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
            solver="liblinear",
        )
    )
    dummy.fit(train[features], train[TARGET_COLUMN])
    baseline.fit(train[features], train[TARGET_COLUMN])

    train_probabilities = baseline.predict_proba(train[features])[:, 1]
    validation_probabilities = baseline.predict_proba(validation[features])[:, 1]
    threshold, validation_f1 = select_threshold(
        validation[TARGET_COLUMN], validation_probabilities
    )
    test_probabilities = baseline.predict_proba(test[features])[:, 1]
    dummy_train_probabilities = dummy.predict_proba(train[features])[:, 1]
    dummy_validation_probabilities = dummy.predict_proba(validation[features])[:, 1]
    dummy_test_probabilities = dummy.predict_proba(test[features])[:, 1]

    metrics = {
        "dummy": {
            "train": evaluate_predictions(train, dummy_train_probabilities, 0.5),
            "validation": evaluate_predictions(
                validation, dummy_validation_probabilities, 0.5
            ),
            "test": evaluate_predictions(test, dummy_test_probabilities, 0.5),
        },
        "logistic_regression": {
            "train": evaluate_predictions(train, train_probabilities, threshold),
            "validation": evaluate_predictions(
                validation, validation_probabilities, threshold
            ),
            "test": evaluate_predictions(test, test_probabilities, threshold),
        },
    }
    metadata: dict[str, object] = {
        "model_version": model_version,
        "dataset_version": _dataset_version(manifest),
        "source_checksum": manifest["source_checksum"],
        "prediction_horizon": _prediction_horizon(manifest),
        "feature_list": features,
        "excluded_columns": sorted(
            column for column in train.columns if column not in features
        ),
        "parameters": {
            "random_seed": seed,
            "preprocessing": {
                "missing_values": "median",
                "constant_features": "variance_threshold_0",
                "scaling": "standard",
            },
            "dummy_classifier": {"strategy": "prior", "threshold": 0.5},
            "logistic_regression": {
                "class_weight": "balanced",
                "max_iter": 2000,
                "random_state": seed,
                "solver": "liblinear",
            },
        },
        "threshold_selection": {
            "split": "validation",
            "metric": "f1",
            "threshold": threshold,
            "validation_f1": validation_f1,
        },
        "evaluation_metrics": metrics,
    }

    model_path, metadata_path = save_model_artifacts(
        baseline, metadata, artifacts_dir, model_version
    )

    if track_with_mlflow:
        from maintenance_prediction.tracking.mlflow_tracking import (
            MLflowTrackingConfig,
            track_baseline_run,
        )

        tracking_result = track_baseline_run(
            config=MLflowTrackingConfig.from_env(),
            model=baseline,
            metadata=metadata,
            source_manifest_path=Path(processed_dir) / "manifest.json",
            local_model_path=model_path,
            local_metadata_path=metadata_path,
            input_example=train[features].head(5),
        )
        print(
            f"MLflow run: {tracking_result['run_id']}; registered "
            f"{tracking_result['registered_model_name']} version "
            f"{tracking_result['registered_model_version']}"
        )

    test_metrics = metrics["logistic_regression"]["test"]["row_level"]
    print(f"Dataset version: {metadata['dataset_version']}")
    print(f"Features: {len(features)}")
    print(f"Validation-selected threshold: {threshold:.6f}")
    print(
        "Test row metrics: "
        + ", ".join(
            f"{name}={test_metrics[name]:.4f}"
            for name in ("pr_auc", "roc_auc", "precision", "recall", "f1")
        )
    )
    print(f"Test confusion matrix: {test_metrics['confusion_matrix']}")
    print(f"Test class distribution: {test_metrics['class_distribution']}")
    print(f"Model artifact: {model_path}")
    print(f"Model metadata: {metadata_path}")
    return baseline, metadata
