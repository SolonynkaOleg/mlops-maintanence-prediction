"""Evaluate a SageMaker candidate against the latest approved registry model."""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
import joblib
import numpy as np

from maintenance_prediction.sagemaker_pipeline.definition import promotion_gate_result
from maintenance_prediction.training.baseline import evaluate_predictions, load_training_splits


def _find_artifacts(root: Path) -> tuple[Path, Path]:
    models = sorted(root.rglob("*.joblib"))
    metadata = sorted(root.rglob("*.metadata.json"))
    if len(models) != 1 or len(metadata) != 1:
        raise RuntimeError("model artifact must contain one joblib and one metadata file")
    return models[0], metadata[0]


def _extract_archive(source: Path, destination: Path) -> None:
    archives = sorted(source.rglob("*.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError("candidate input must contain exactly one model.tar.gz")
    _safe_extract(archives[0], destination)


def _safe_extract(archive_path: Path, destination: Path) -> None:
    destination_root = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination_root not in target.parents and target != destination_root:
                raise RuntimeError("model archive contains an unsafe path")
        archive.extractall(destination)


def _download_s3(uri: str, destination: Path) -> None:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise RuntimeError("registry model data must be an S3 URI")
    boto3.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(destination))


def _metrics(model: object, metadata: dict[str, object], test: object) -> tuple[dict[str, object], bool]:
    features = list(metadata["feature_list"])
    threshold = float(metadata["threshold_selection"]["threshold"])
    try:
        probabilities = model.predict_proba(test[features])[:, 1]
        compatible = bool(
            len(probabilities) == len(test)
            and np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all()
        )
    except Exception:
        return {}, False
    return evaluate_predictions(test, probabilities, threshold), compatible


def _latest_approved(group_name: str) -> dict[str, object] | None:
    client = boto3.client("sagemaker")
    response = client.list_model_packages(
        ModelPackageGroupName=group_name,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    summaries = response.get("ModelPackageSummaryList", [])
    if not summaries:
        return None
    return client.describe_model_package(ModelPackageName=summaries[0]["ModelPackageArn"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("/opt/ml/processing/input/data"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("/opt/ml/processing/input/candidate"))
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/ml/processing/evaluation"))
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--model-group-name", required=True)
    parser.add_argument("--minimum-pr-auc-improvement", type=float, default=0.01)
    parser.add_argument("--maximum-recall-drop", type=float, default=0.02)
    parser.add_argument("--deployment-enabled", default="false")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits, manifest = load_training_splits(args.dataset_dir)
    if str(manifest["dataset_version"]) != args.dataset_version:
        raise RuntimeError("evaluation manifest does not match DatasetVersion")
    test = splits["test"]

    with tempfile.TemporaryDirectory() as temporary:
        candidate_root = Path(temporary) / "candidate"
        candidate_root.mkdir()
        _extract_archive(args.candidate_dir, candidate_root)
        candidate_model_path, candidate_metadata_path = _find_artifacts(candidate_root)
        candidate_model = joblib.load(candidate_model_path)
        candidate_metadata = json.loads(candidate_metadata_path.read_text(encoding="utf-8"))
        candidate_metrics, candidate_compatible = _metrics(candidate_model, candidate_metadata, test)

        champion_package = _latest_approved(args.model_group_name)
        champion_metrics: dict[str, object] | None = None
        champion_arn: str | None = None
        if champion_package is not None:
            champion_arn = str(champion_package["ModelPackageArn"])
            containers = champion_package["InferenceSpecification"]["Containers"]
            champion_archive = Path(temporary) / "champion.tar.gz"
            _download_s3(str(containers[0]["ModelDataUrl"]), champion_archive)
            champion_root = Path(temporary) / "champion"
            champion_root.mkdir()
            _safe_extract(champion_archive, champion_root)
            champion_model_path, champion_metadata_path = _find_artifacts(champion_root)
            champion_model = joblib.load(champion_model_path)
            champion_metadata = json.loads(champion_metadata_path.read_text(encoding="utf-8"))
            champion_metrics, champion_compatible = _metrics(champion_model, champion_metadata, test)
            if not champion_compatible:
                raise RuntimeError("approved champion failed compatibility smoke test")

        candidate_row = candidate_metrics.get("row_level", {})
        champion_row = champion_metrics.get("row_level", {}) if champion_metrics else {}
        if champion_package is None:
            gates = {
                "approved": candidate_compatible,
                "gates": {
                    "minimum_pr_auc_improvement": {"passed": True, "actual": None, "required": args.minimum_pr_auc_improvement, "reason": "no approved champion"},
                    "recall_tolerance": {"passed": True, "actual": None, "minimum_allowed": -args.maximum_recall_drop, "reason": "no approved champion"},
                    "artifact_loading": {"passed": True},
                    "inference_smoke_test": {"passed": candidate_compatible},
                },
            }
        else:
            gates = promotion_gate_result(
                champion_pr_auc=float(champion_row["pr_auc"]),
                challenger_pr_auc=float(candidate_row["pr_auc"]) if candidate_row else None,
                champion_recall=float(champion_row["recall"]),
                challenger_recall=float(candidate_row["recall"]) if candidate_row else None,
                artifact_loaded=True,
                inference_smoke_passed=candidate_compatible,
                minimum_pr_auc_improvement=args.minimum_pr_auc_improvement,
                maximum_recall_drop=args.maximum_recall_drop,
            )

    report = {
        "report_version": 1,
        "dataset_version": args.dataset_version,
        "model_group_name": args.model_group_name,
        "champion_model_package_arn": champion_arn,
        "champion_metrics": champion_metrics,
        "candidate_metrics": candidate_metrics,
        "gates": gates["gates"],
        "approved": bool(gates["approved"]),
        "promotion_decision": "accepted" if gates["approved"] else "rejected",
        "deployment_requested": args.deployment_enabled.lower() == "true",
        "pipeline_execution_id": os.getenv("SAGEMAKER_PIPELINE_EXECUTION_ID"),
    }
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
