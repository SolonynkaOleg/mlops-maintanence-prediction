"""CLI used by the versioned KFP component image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from maintenance_prediction.kfp_pipeline import runtime


def _write(path: str, value: object) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(value), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    resolve = commands.add_parser("resolve")
    resolve.add_argument("--dataset-version", required=True)
    resolve.add_argument("--dataset-version-output", required=True)
    resolve.add_argument("--raw-uri-output", required=True)
    resolve.add_argument("--verification-output", required=True)

    process = commands.add_parser("process")
    process.add_argument("--dataset-version", required=True)
    process.add_argument("--processed-uri-output", required=True)
    process.add_argument("--objects-output", required=True)

    tune = commands.add_parser("tune")
    tune.add_argument("--dataset-version", required=True)
    tune.add_argument("--enabled", required=True)
    tune.add_argument("--parameters-output", required=True)

    train = commands.add_parser("train")
    train.add_argument("--dataset-version", required=True)
    train.add_argument("--run-key", required=True)
    train.add_argument("--parameters-json", required=True)
    train.add_argument("--run-id-output", required=True)
    train.add_argument("--model-version-output", required=True)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--dataset-version", required=True)
    evaluate.add_argument("--run-key", required=True)
    evaluate.add_argument("--challenger-version", required=True)
    evaluate.add_argument("--report-uri-output", required=True)
    evaluate.add_argument("--approved-output", required=True)
    evaluate.add_argument("--evaluation-run-id-output", required=True)
    evaluate.add_argument("--metrics-output", required=True)

    promote = commands.add_parser("promote")
    promote.add_argument("--report-uri", required=True)
    promote.add_argument("--decision-output", required=True)
    promote.add_argument("--champion-version-output", required=True)

    verify = commands.add_parser("verify-serving")
    verify.add_argument("--champion-version", required=True)
    verify.add_argument("--serving-version-output", required=True)
    verify.add_argument("--serving-run-id-output", required=True)

    smoke = commands.add_parser("smoke-test")
    smoke.add_argument("--dataset-version", required=True)
    smoke.add_argument("--result-output", required=True)

    summary = commands.add_parser("summary")
    for name in (
        "dataset-version", "airflow-run-id", "kfp-run-id", "mlflow-run-id",
        "registered-model-version", "evaluation-run-id", "metrics-json",
        "decision", "champion-version", "serving-run-id", "smoke-json",
    ):
        summary.add_argument(f"--{name}", required=True)
    summary.add_argument("--summary-uri-output", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "resolve":
        result = runtime.resolve_dataset(args.dataset_version)
        _write(args.dataset_version_output, result["dataset_version"])
        _write(args.raw_uri_output, result["raw_uri"])
        _write(args.verification_output, result["verified_objects_json"])
    elif args.command == "process":
        result = runtime.process_dataset(args.dataset_version)
        _write(args.processed_uri_output, result["processed_uri"])
        _write(args.objects_output, result["objects_json"])
    elif args.command == "tune":
        enabled = args.enabled.lower() in {"1", "true", "yes"}
        _write(args.parameters_output, runtime.tune_parameters(args.dataset_version, enabled))
    elif args.command == "train":
        result = runtime.train_candidate(
            args.dataset_version, args.run_key, args.parameters_json
        )
        _write(args.run_id_output, result["run_id"])
        _write(args.model_version_output, result["registered_model_version"])
    elif args.command == "evaluate":
        result = runtime.evaluate_candidate(
            args.dataset_version, args.run_key, args.challenger_version
        )
        _write(args.report_uri_output, result["report_uri"])
        _write(args.approved_output, result["approved"])
        _write(args.evaluation_run_id_output, result["evaluation_run_id"])
        _write(args.metrics_output, result["metrics_json"])
    elif args.command == "promote":
        result = runtime.apply_decision(args.report_uri)
        _write(args.decision_output, result["decision"])
        _write(args.champion_version_output, result["champion_version"])
    elif args.command == "verify-serving":
        result = runtime.verify_serving(args.champion_version)
        _write(args.serving_version_output, result["mlflow_model_version"])
        _write(args.serving_run_id_output, result["mlflow_run_id"])
    elif args.command == "smoke-test":
        _write(args.result_output, json.dumps(runtime.smoke_test(args.dataset_version), sort_keys=True))
    elif args.command == "summary":
        result = runtime.finalize_summary(
            dataset_version=args.dataset_version,
            airflow_run_id=args.airflow_run_id,
            kfp_run_id=args.kfp_run_id,
            mlflow_run_id=args.mlflow_run_id,
            registered_model_version=args.registered_model_version,
            evaluation_run_id=args.evaluation_run_id,
            metrics_json=args.metrics_json,
            decision=args.decision,
            champion_version=args.champion_version,
            serving_run_id=args.serving_run_id,
            smoke_json=args.smoke_json,
        )
        _write(args.summary_uri_output, _summary_uri(str(result["key"])))
    return 0


def _summary_uri(key: str) -> str:
    store = runtime.storage_from_env()
    return f"s3://{store.settings.bucket}/{key}"


if __name__ == "__main__":
    raise SystemExit(main())
