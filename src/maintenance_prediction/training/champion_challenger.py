"""Deterministic champion/challenger training, evaluation, and registry actions."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from maintenance_prediction.tracking.mlflow_tracking import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    MLflowTrackingConfig,
    RegisteredModelContext,
    get_model_version_by_alias_or_none,
    get_or_create_experiment,
    load_registered_model_context,
    track_training_run,
)
from maintenance_prediction.training.baseline import (
    TARGET_COLUMN,
    _dataset_version,
    _validate_targets,
    _write_json,
    build_model_pipeline,
    evaluate_predictions,
    load_training_splits,
    select_feature_columns,
)
from maintenance_prediction.training.challenger import (
    DEFAULT_CHALLENGER_VERSION,
    fit_challenger,
)
from maintenance_prediction.training.governance import (
    ModelGovernanceError,
    PromotionRejectedError,
    PromotionRules,
)

DEFAULT_REPORT_PATH = Path("artifacts/evaluations/latest.json")


def _all_gates_pass(gates: dict[str, dict[str, object]]) -> bool:
    return all(bool(gate.get("passed")) for gate in gates.values())


def ensure_initial_champion(
    config: MLflowTrackingConfig, approved_baseline_version: str | None = None
) -> str:
    """Assign the newest approved Logistic Regression only if champion is absent."""
    client = MlflowClient(tracking_uri=config.tracking_uri)
    existing = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHAMPION_ALIAS
    )
    if existing is not None:
        return str(existing.version)

    versions = client.search_model_versions(
        f"name = '{config.registered_model_name}'"
    )
    approved = []
    for version in versions:
        if approved_baseline_version is not None and str(version.version) != str(
            approved_baseline_version
        ):
            continue
        run = client.get_run(version.run_id)
        family = version.tags.get("model_family") or run.data.tags.get("model_family")
        status = version.tags.get("validation_status") or run.data.tags.get(
            "validation_status"
        )
        if family in {"baseline", "logistic_regression"} and status == "passed":
            approved.append(version)
    if not approved:
        raise ModelGovernanceError(
            "no approved Logistic Regression version is available to bootstrap champion"
        )
    selected = max(approved, key=lambda item: int(item.version))
    client.set_registered_model_alias(
        config.registered_model_name, CHAMPION_ALIAS, selected.version
    )
    client.set_model_version_tag(
        config.registered_model_name,
        selected.version,
        "promotion_status",
        "initial_champion",
    )
    return str(selected.version)


def train_challenger(
    processed_dir: Path,
    artifacts_dir: Path,
    *,
    seed: int = 42,
    model_version: str = DEFAULT_CHALLENGER_VERSION,
    tracking_config: MLflowTrackingConfig | None = None,
    model_parameters: dict[str, int] | None = None,
    run_tags: dict[str, str] | None = None,
) -> tuple[Pipeline, dict[str, object], dict[str, str]]:
    """Fit a challenger and register it in the existing local MLflow workflow."""
    model, metadata, model_path, metadata_path, input_example = fit_challenger(
        processed_dir,
        artifacts_dir,
        seed=seed,
        model_version=model_version,
        model_parameters=model_parameters,
    )
    config = tracking_config or MLflowTrackingConfig.from_env()
    tracking = track_training_run(
        config=config,
        model=model,
        metadata=metadata,
        source_manifest_path=Path(processed_dir) / "manifest.json",
        local_model_path=model_path,
        local_metadata_path=metadata_path,
        input_example=input_example,
        model_family="random_forest",
        alias=CHALLENGER_ALIAS,
        extra_tags=run_tags,
    )
    evaluation_metrics = metadata["evaluation_metrics"]
    threshold_selection = metadata["threshold_selection"]
    assert isinstance(evaluation_metrics, dict)
    assert isinstance(threshold_selection, dict)
    row_metrics = evaluation_metrics["random_forest"]["test"]["row_level"]
    threshold = float(threshold_selection["threshold"])
    print(
        f"Challenger registered as version {tracking['registered_model_version']} "
        f"with alias {CHALLENGER_ALIAS}"
    )
    print(
        f"Challenger test PR-AUC={row_metrics['pr_auc']:.4f}, "
        f"recall={row_metrics['recall']:.4f}, threshold={threshold:.6f}"
    )
    return model, metadata, tracking


def select_challenger_parameters(
    processed_dir: Path,
    *,
    enabled: bool | None = None,
    seed: int = 42,
    maximum_trials: int | None = None,
) -> dict[str, object]:
    """Optionally select a small deterministic RF configuration on validation."""
    if enabled is None:
        enabled = os.getenv("HYPERPARAM_SEARCH_ENABLED", "false").lower() in {
            "1",
            "true",
            "yes",
        }
    defaults = {"n_estimators": 300, "min_samples_leaf": 2}
    if not enabled:
        return {"enabled": False, "parameters": defaults, "trials": []}
    trials_limit = maximum_trials or int(os.getenv("HYPERPARAM_SEARCH_MAX_TRIALS", "2"))
    if trials_limit <= 0:
        raise ModelGovernanceError("hyperparameter search trials must be positive")
    estimators = [
        int(value.strip())
        for value in os.getenv("HYPERPARAM_SEARCH_N_ESTIMATORS", "150,300").split(",")
    ]
    leaves = [
        int(value.strip())
        for value in os.getenv("HYPERPARAM_SEARCH_MIN_SAMPLES_LEAF", "2,4").split(",")
    ]
    candidates = [
        {"n_estimators": trees, "min_samples_leaf": leaf}
        for trees in estimators
        for leaf in leaves
    ][:trials_limit]
    if not candidates or any(
        value <= 0 for candidate in candidates for value in candidate.values()
    ):
        raise ModelGovernanceError("hyperparameter search candidates are invalid")

    splits, _ = load_training_splits(Path(processed_dir))
    _validate_targets(splits)
    features = select_feature_columns(splits["train"])
    results: list[dict[str, object]] = []
    for candidate in candidates:
        model = build_model_pipeline(
            RandomForestClassifier(
                **candidate,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            )
        )
        model.fit(splits["train"][features], splits["train"][TARGET_COLUMN])
        probabilities = model.predict_proba(splits["validation"][features])[:, 1]
        results.append(
            {
                "parameters": candidate,
                "validation_pr_auc": float(
                    average_precision_score(
                        splits["validation"][TARGET_COLUMN], probabilities
                    )
                ),
            }
        )
    results.sort(
        key=lambda item: (
            -float(item["validation_pr_auc"]),
            int(item["parameters"]["n_estimators"]),  # type: ignore[index]
            int(item["parameters"]["min_samples_leaf"]),  # type: ignore[index]
        )
    )
    return {
        "enabled": True,
        "parameters": results[0]["parameters"],
        "trials": results,
    }


def _smoke_inference(context: RegisteredModelContext, frame: pd.DataFrame) -> bool:
    missing = [feature for feature in context.features if feature not in frame.columns]
    if missing:
        return False
    sample = frame[list(context.features)].head(5)
    try:
        probabilities = context.model.predict_proba(sample)[:, 1]
    except Exception:
        return False
    return bool(
        len(probabilities) == len(sample)
        and np.isfinite(probabilities).all()
        and ((probabilities >= 0) & (probabilities <= 1)).all()
    )


def _model_metrics(
    context: RegisteredModelContext, test: pd.DataFrame
) -> dict[str, object]:
    probabilities = context.model.predict_proba(test[list(context.features)])[:, 1]
    return evaluate_predictions(test, probabilities, context.threshold)


def compare_models(
    processed_dir: Path,
    *,
    tracking_config: MLflowTrackingConfig | None = None,
    rules: PromotionRules | None = None,
    report_path: Path = DEFAULT_REPORT_PATH,
    approved_baseline_version: str | None = None,
) -> dict[str, object]:
    """Compare frozen aliases on the same test data and log every promotion gate."""
    config = tracking_config or MLflowTrackingConfig.from_env()
    rules = rules or PromotionRules.from_env()
    champion_version = ensure_initial_champion(config, approved_baseline_version)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    challenger_version = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHALLENGER_ALIAS
    )
    if challenger_version is None:
        raise ModelGovernanceError("challenger alias is not assigned")
    if str(challenger_version.version) == champion_version:
        raise ModelGovernanceError("champion and challenger must be different versions")

    splits, manifest = load_training_splits(Path(processed_dir))
    test = splits["test"]
    dataset_version = _dataset_version(manifest)
    champion = load_registered_model_context(config, alias=CHAMPION_ALIAS)
    challenger: RegisteredModelContext | None = None
    artifact_error: str | None = None
    try:
        challenger = load_registered_model_context(config, alias=CHALLENGER_ALIAS)
    except Exception as exc:
        artifact_error = str(exc)
    if challenger is not None and challenger.dataset_version != dataset_version:
        raise ModelGovernanceError("challenger dataset version differs from test manifest")

    champion_smoke = _smoke_inference(champion, test)
    if not champion_smoke:
        raise ModelGovernanceError("champion failed inference smoke test")
    champion_metrics = _model_metrics(champion, test)
    challenger_smoke = challenger is not None and _smoke_inference(challenger, test)
    challenger_metrics = (
        _model_metrics(challenger, test) if challenger is not None and challenger_smoke else None
    )
    champion_row = champion_metrics["row_level"]
    challenger_row = challenger_metrics["row_level"] if challenger_metrics else None
    gates = rules.evaluate(
        champion_pr_auc=float(champion_row["pr_auc"]),
        challenger_pr_auc=(
            float(challenger_row["pr_auc"]) if challenger_row is not None else None
        ),
        champion_recall=float(champion_row["recall"]),
        challenger_recall=(
            float(challenger_row["recall"]) if challenger_row is not None else None
        ),
        artifact_loaded=challenger is not None,
        inference_smoke_passed=bool(challenger_smoke),
    )
    report: dict[str, object] = {
        "report_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "registered_model_name": config.registered_model_name,
        "dataset_version": dataset_version,
        "champion": {
            "version": champion.version,
            "run_id": champion.run_id,
            "threshold": champion.threshold,
            "metrics": champion_metrics,
        },
        "challenger": {
            "version": str(challenger_version.version),
            "run_id": challenger_version.run_id,
            "threshold": challenger.threshold if challenger else None,
            "metrics": challenger_metrics,
            "artifact_error": artifact_error,
        },
        "rules": {
            "primary_metric": "test.row_level.pr_auc",
            "minimum_pr_auc_improvement": rules.minimum_pr_auc_improvement,
            "maximum_recall_drop": rules.maximum_recall_drop,
        },
        "gates": gates,
        "approved_for_promotion": _all_gates_pass(gates),
    }

    mlflow.set_tracking_uri(config.tracking_uri)
    experiment_id = get_or_create_experiment(client, config)
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=f"compare-v{champion.version}-vs-v{challenger_version.version}",
    ) as evaluation_run:
        report["evaluation_run_id"] = evaluation_run.info.run_id
        mlflow.log_params(
            {
                "champion_version": champion.version,
                "challenger_version": str(challenger_version.version),
                "dataset_version": dataset_version,
                "primary_metric": "pr_auc",
                "minimum_pr_auc_improvement": rules.minimum_pr_auc_improvement,
                "maximum_recall_drop": rules.maximum_recall_drop,
            }
        )
        comparison_metrics = {
            "champion.test.pr_auc": float(champion_row["pr_auc"]),
            "champion.test.recall": float(champion_row["recall"]),
            "challenger.test.pr_auc": float(challenger_row["pr_auc"])
            if challenger_row
            else float("nan"),
            "challenger.test.recall": float(challenger_row["recall"])
            if challenger_row
            else float("nan"),
            "delta.test.pr_auc": float(gates["minimum_pr_auc_improvement"]["actual"])
            if gates["minimum_pr_auc_improvement"]["actual"] is not None
            else float("nan"),
            "delta.test.recall": float(gates["recall_tolerance"]["actual"])
            if gates["recall_tolerance"]["actual"] is not None
            else float("nan"),
        }
        mlflow.log_metrics(comparison_metrics)
        mlflow.log_dict(report, "reports/champion_challenger_evaluation.json")
    evaluation_run_id = str(report["evaluation_run_id"])
    client.set_model_version_tag(
        config.registered_model_name,
        str(challenger_version.version),
        "evaluation_run_id",
        evaluation_run_id,
    )
    client.set_model_version_tag(
        config.registered_model_name,
        str(challenger_version.version),
        "gate_result",
        "approved" if report["approved_for_promotion"] else "rejected",
    )

    exact_path = report_path.parent / (
        f"champion-v{champion.version}-vs-challenger-v{challenger_version.version}.json"
    )
    _write_json(report, exact_path)
    _write_json(report, report_path)
    print(
        f"Comparison: champion v{champion.version} vs challenger "
        f"v{challenger_version.version}; approved={report['approved_for_promotion']}"
    )
    for name, gate in gates.items():
        print(f"  {name}: {'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Evaluation report: {report_path}")
    return report


def _read_report(report_path: Path) -> dict[str, object]:
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelGovernanceError(f"could not read evaluation report: {exc}") from exc
    if not isinstance(report, dict) or "gates" not in report:
        raise ModelGovernanceError("evaluation report is invalid")
    return report


def promote_challenger(
    report_path: Path = DEFAULT_REPORT_PATH,
    tracking_config: MLflowTrackingConfig | None = None,
) -> str:
    """Explicitly promote only a challenger whose recorded gates all passed."""
    config = tracking_config or MLflowTrackingConfig.from_env()
    report = _read_report(report_path)
    if not report.get("approved_for_promotion") or not _all_gates_pass(report["gates"]):  # type: ignore[arg-type]
        raise PromotionRejectedError("challenger failed one or more promotion gates")
    if report.get("registered_model_name") != config.registered_model_name:
        raise ModelGovernanceError("report model name differs from configured registry")
    champion_version = str(report["champion"]["version"])  # type: ignore[index]
    challenger_version = str(report["challenger"]["version"])  # type: ignore[index]
    client = MlflowClient(tracking_uri=config.tracking_uri)
    current_champion = client.get_model_version_by_alias(
        config.registered_model_name, CHAMPION_ALIAS
    )
    current_challenger = client.get_model_version_by_alias(
        config.registered_model_name, CHALLENGER_ALIAS
    )
    if str(current_champion.version) != champion_version or str(
        current_challenger.version
    ) != challenger_version:
        raise ModelGovernanceError("registry aliases changed after this evaluation")
    load_registered_model_context(config, version=challenger_version)
    client.set_registered_model_alias(
        config.registered_model_name, CHAMPION_ALIAS, challenger_version
    )
    client.delete_registered_model_alias(config.registered_model_name, CHALLENGER_ALIAS)
    client.set_model_version_tag(
        config.registered_model_name,
        champion_version,
        "promotion_status",
        "previous_champion",
    )
    client.set_model_version_tag(
        config.registered_model_name,
        challenger_version,
        "promotion_status",
        "champion",
    )
    client.set_model_version_tag(
        config.registered_model_name,
        challenger_version,
        "promotion_evaluation_run_id",
        str(report.get("evaluation_run_id", "")),
    )
    print(
        f"Promoted version {challenger_version}; previous champion "
        f"version {champion_version} remains registered for rollback"
    )
    return challenger_version


def reject_challenger(
    reason: str,
    report_path: Path = DEFAULT_REPORT_PATH,
    tracking_config: MLflowTrackingConfig | None = None,
) -> str:
    """Explicitly reject the evaluated challenger without moving champion."""
    if not reason.strip():
        raise ModelGovernanceError("rejection reason must not be empty")
    config = tracking_config or MLflowTrackingConfig.from_env()
    report = _read_report(report_path)
    challenger_version = str(report["challenger"]["version"])  # type: ignore[index]
    client = MlflowClient(tracking_uri=config.tracking_uri)
    current = client.get_model_version_by_alias(
        config.registered_model_name, CHALLENGER_ALIAS
    )
    if str(current.version) != challenger_version:
        raise ModelGovernanceError("challenger alias changed after this evaluation")
    client.set_model_version_tag(
        config.registered_model_name, challenger_version, "promotion_status", "rejected"
    )
    client.set_model_version_tag(
        config.registered_model_name, challenger_version, "rejection_reason", reason
    )
    client.delete_registered_model_alias(config.registered_model_name, CHALLENGER_ALIAS)
    print(f"Rejected challenger version {challenger_version}: {reason}")
    return challenger_version


def rollback_champion(
    version: str, tracking_config: MLflowTrackingConfig | None = None
) -> str:
    """Move champion to an explicitly selected, loadable historical version."""
    config = tracking_config or MLflowTrackingConfig.from_env()
    target = load_registered_model_context(config, version=str(version))
    client = MlflowClient(tracking_uri=config.tracking_uri)
    current = get_model_version_by_alias_or_none(
        client, config.registered_model_name, CHAMPION_ALIAS
    )
    if current is not None:
        client.set_model_version_tag(
            config.registered_model_name,
            current.version,
            "promotion_status",
            "rolled_back_from",
        )
    client.set_registered_model_alias(
        config.registered_model_name, CHAMPION_ALIAS, target.version
    )
    client.set_model_version_tag(
        config.registered_model_name, target.version, "promotion_status", "champion_rollback"
    )
    print(f"Champion alias now points to version {target.version}")
    return target.version
