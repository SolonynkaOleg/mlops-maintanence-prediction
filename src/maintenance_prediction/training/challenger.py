"""Registry-neutral fitting for the deterministic tree-based challenger."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from maintenance_prediction.training.baseline import (
    TARGET_COLUMN,
    _dataset_version,
    _prediction_horizon,
    _validate_targets,
    build_model_pipeline,
    evaluate_predictions,
    load_training_splits,
    save_model_artifacts,
    select_feature_columns,
    select_threshold,
)
from maintenance_prediction.training.governance import ModelGovernanceError

DEFAULT_CHALLENGER_VERSION = "random-forest-v1"


def fit_challenger(
    processed_dir: Path,
    artifacts_dir: Path,
    *,
    seed: int = 42,
    model_version: str = DEFAULT_CHALLENGER_VERSION,
    model_parameters: dict[str, int] | None = None,
) -> tuple[Pipeline, dict[str, object], Path, Path, pd.DataFrame]:
    """Fit and serialize the challenger without coupling it to a model registry."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ModelGovernanceError("random seed must be an integer")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_version):
        raise ModelGovernanceError("model version contains unsafe characters")
    splits, manifest = load_training_splits(Path(processed_dir))
    _validate_targets(splits)
    features = select_feature_columns(splits["train"])
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    selected_parameters = {"n_estimators": 300, "min_samples_leaf": 2}
    if model_parameters:
        unknown = set(model_parameters) - set(selected_parameters)
        if unknown:
            raise ModelGovernanceError(
                "unsupported challenger parameter(s): " + ", ".join(sorted(unknown))
            )
        selected_parameters.update(model_parameters)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in selected_parameters.values()
    ):
        raise ModelGovernanceError("challenger parameters must be positive integers")

    model = build_model_pipeline(
        RandomForestClassifier(
            n_estimators=selected_parameters["n_estimators"],
            min_samples_leaf=selected_parameters["min_samples_leaf"],
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
    )
    model.fit(train[features], train[TARGET_COLUMN])
    probabilities = {
        "train": model.predict_proba(train[features])[:, 1],
        "validation": model.predict_proba(validation[features])[:, 1],
        "test": model.predict_proba(test[features])[:, 1],
    }
    threshold, validation_f1 = select_threshold(
        validation[TARGET_COLUMN], probabilities["validation"]
    )
    metrics = {
        "random_forest": {
            split: evaluate_predictions(splits[split], values, threshold)
            for split, values in probabilities.items()
        }
    }
    metadata: dict[str, object] = {
        "model_version": model_version,
        "model_family": "random_forest",
        "dataset_version": _dataset_version(manifest),
        "source_checksum": manifest["source_checksum"],
        "prediction_horizon": _prediction_horizon(manifest),
        "feature_list": features,
        "excluded_columns": sorted(column for column in train.columns if column not in features),
        "parameters": {
            "random_seed": seed,
            "preprocessing": {
                "missing_values": "median",
                "constant_features": "variance_threshold_0",
                "scaling": "standard",
            },
            "random_forest": {
                **selected_parameters,
                "max_features": "sqrt",
                "class_weight": "balanced_subsample",
                "random_state": seed,
                "n_jobs": 1,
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
        model, metadata, artifacts_dir, model_version
    )
    return model, metadata, model_path, metadata_path, train[features].head(5)
