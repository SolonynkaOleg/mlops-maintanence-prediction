"""Package, validate, create, and manually start the SageMaker pipeline."""

from __future__ import annotations

import argparse
import json
import os
import tarfile
from pathlib import Path

import boto3

from maintenance_prediction.sagemaker_pipeline.definition import SageMakerPipelineConfig
from maintenance_prediction.sagemaker_pipeline.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
ENTRYPOINT_ROOT = SOURCE_ROOT / "maintenance_prediction" / "sagemaker_pipeline" / "entrypoints"
REQUIREMENTS = ROOT / "deploy" / "sagemaker" / "requirements.txt"


def package_source(destination: Path) -> Path:
    """Create the script-mode source archive without data or trained artifacts."""
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for entrypoint in sorted(ENTRYPOINT_ROOT.glob("*.py")):
            if entrypoint.name != "__init__.py":
                archive.add(entrypoint, arcname=entrypoint.name)
        for source in sorted((SOURCE_ROOT / "maintenance_prediction").rglob("*.py")):
            archive.add(source, arcname=source.relative_to(SOURCE_ROOT).as_posix())
        archive.add(REQUIREMENTS, arcname="requirements.txt")
    return destination


def _config(args: argparse.Namespace) -> SageMakerPipelineConfig:
    return SageMakerPipelineConfig(
        role_arn=args.role_arn,
        code_s3_uri=args.code_s3_uri,
        region=args.region,
        pipeline_name=args.pipeline_name,
        project=args.project,
        environment=args.environment,
        enable_tuning=args.enable_tuning,
        tuning_max_jobs=args.tuning_max_jobs,
        tuning_parallel_jobs=args.tuning_parallel_jobs,
        local_mode=args.local_mode,
    )


def _session(args: argparse.Namespace, offline: bool) -> boto3.Session:
    if offline:
        os.environ["AWS_ACCESS_KEY_ID"] = "offline"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "offline"
        os.environ.pop("AWS_SESSION_TOKEN", None)
        os.environ["AWS_CONFIG_FILE"] = os.devnull
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
        session = boto3.Session(
            aws_access_key_id="offline",
            aws_secret_access_key="offline",
            region_name=args.region,
        )
        # SageMaker SDK v2 constructs a small number of clients through boto3's
        # default session while compiling. Keep definition generation fully
        # detached from any configured developer profile.
        boto3.setup_default_session(
            aws_access_key_id="offline",
            aws_secret_access_key="offline",
            region_name=args.region,
        )
        return session
    return boto3.Session(profile_name=args.profile, region_name=args.region)


def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--role-arn", required=True)
    parser.add_argument(
        "--code-s3-uri",
        required=True,
        help="Versioned source archive URI ending in sourcedir.tar.gz",
    )
    parser.add_argument("--region", default="eu-central-1")
    parser.add_argument("--profile")
    parser.add_argument("--pipeline-name", default="maintenance-prediction")
    parser.add_argument("--project", default="maintenance-prediction")
    parser.add_argument("--environment", default="dev")
    parser.add_argument("--enable-tuning", action="store_true")
    parser.add_argument("--tuning-max-jobs", type=int, default=4)
    parser.add_argument("--tuning-parallel-jobs", type=int, default=2)
    parser.add_argument("--local-mode", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("package-code")
    package.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/sagemaker/sourcedir.tar.gz"),
    )

    definition = commands.add_parser("definition")
    _add_pipeline_arguments(definition)
    definition.add_argument("--output", type=Path, default=Path("artifacts/sagemaker/pipeline.json"))

    upsert = commands.add_parser("upsert")
    _add_pipeline_arguments(upsert)

    start = commands.add_parser("start")
    _add_pipeline_arguments(start)
    start.add_argument("--parameters", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "package-code":
        print(package_source(args.output))
        return

    config = _config(args)
    offline = args.command == "definition"
    built = build_pipeline(config, boto_session=_session(args, offline))
    if args.command == "definition":
        payload = json.loads(built.definition())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(args.output)
        return
    if args.command == "upsert":
        response = built.pipeline.upsert(role_arn=config.role_arn, tags=config.resource_tags)
        print(json.dumps(response, indent=2, default=str))
        return
    parameters = json.loads(args.parameters.read_text(encoding="utf-8"))
    execution = built.pipeline.start(parameters=parameters)
    print(execution.arn)


if __name__ == "__main__":
    main()
