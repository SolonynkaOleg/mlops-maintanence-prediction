from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from maintenance_prediction.sagemaker_pipeline.definition import (
    SageMakerPipelineConfig,
    promotion_gate_result,
)

ROLE = "arn:aws:iam::123456789012:role/maintenance-prediction-dev-sagemaker-execution"


def test_pipeline_parameters_cover_the_public_contract() -> None:
    config = SageMakerPipelineConfig(role_arn=ROLE)
    parameters = {item["name"]: item for item in config.parameter_blueprint()}

    assert {
        "S3Bucket",
        "RawPrefix",
        "ProcessedPrefix",
        "ModelPrefix",
        "SummaryPrefix",
        "DatasetVersion",
        "FrameworkImageUri",
        "PredictionHorizon",
        "ProcessingInstanceType",
        "TrainingInstanceType",
        "ModelGroupName",
        "EndpointName",
        "EnableDeployment",
        "UseServerlessInference",
        "ServerlessMemorySizeMB",
        "ServerlessMaxConcurrency",
    } <= parameters.keys()
    assert parameters["PredictionHorizon"]["default"] == 30
    assert parameters["EnableDeployment"]["default"] is False
    assert parameters["UseServerlessInference"]["default"] is True


@pytest.mark.parametrize("tuning", [False, True])
def test_step_dependencies_and_optional_tuning(tuning: bool) -> None:
    steps = SageMakerPipelineConfig(role_arn=ROLE, enable_tuning=tuning).step_blueprint()
    by_name = {step["name"]: step for step in steps}
    training = "TuneChallenger" if tuning else "TrainChallenger"

    assert by_name[training]["depends_on"] == ["ValidateAndPrepare"]
    assert by_name["EvaluateAndCompare"]["depends_on"] == [training]
    assert by_name["ApplyPromotionGates"]["if_steps"] == [
        "RegisterAcceptedModel",
        "FinalizeAcceptedSummary",
    ]
    assert by_name["ApplyPromotionGates"]["else_steps"] == [
        "RegisterRejectedModel",
        "FinalizeRejectedSummary",
    ]
    assert by_name["DeployWhenEnabled"]["if_steps"] == [
        "DeployEndpoint",
        "SmokeTestEndpoint",
    ]


def test_local_mode_rejects_unsupported_tuning() -> None:
    with pytest.raises(ValueError, match="does not support TuningStep"):
        SageMakerPipelineConfig(role_arn=ROLE, local_mode=True, enable_tuning=True)


@pytest.mark.parametrize(
    "field",
    ["processing_max_runtime_seconds", "training_max_runtime_seconds"],
)
def test_job_runtime_limits_must_be_positive(field: str) -> None:
    with pytest.raises(ValueError, match=f"{field} must be positive"):
        SageMakerPipelineConfig(role_arn=ROLE, **{field: 0})


def test_condition_logic_matches_promotion_boundaries() -> None:
    accepted = promotion_gate_result(
        champion_pr_auc=0.60,
        challenger_pr_auc=0.61,
        champion_recall=0.80,
        challenger_recall=0.78,
        artifact_loaded=True,
        inference_smoke_passed=True,
    )
    rejected = promotion_gate_result(
        champion_pr_auc=0.60,
        challenger_pr_auc=0.609,
        champion_recall=0.80,
        challenger_recall=0.80,
        artifact_loaded=True,
        inference_smoke_passed=True,
    )

    assert accepted["approved"] is True
    assert accepted["gates"]["recall_tolerance"]["passed"] is True
    assert rejected["approved"] is False
    assert rejected["gates"]["minimum_pr_auc_improvement"]["passed"] is False


def test_generated_pipeline_definition_is_offline_and_well_formed(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sagemaker")
    import boto3

    from maintenance_prediction.sagemaker_pipeline.pipeline import build_pipeline

    monkeypatch.setenv("SAGEMAKER_TELEMETRY_OPT_OUT", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "offline")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "offline")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    boto3.setup_default_session(
        aws_access_key_id="offline",
        aws_secret_access_key="offline",
        region_name="eu-central-1",
    )
    session = boto3.Session(
        aws_access_key_id="offline",
        aws_secret_access_key="offline",
        region_name="eu-central-1",
    )
    definition = json.loads(
        build_pipeline(SageMakerPipelineConfig(role_arn=ROLE), boto_session=session).definition()
    )

    assert {parameter["Name"] for parameter in definition["Parameters"]} >= {
        "S3Bucket",
        "DatasetVersion",
        "EnableDeployment",
    }
    names = {step["Name"] for step in definition["Steps"]}
    assert {
        "ValidateAndPrepare",
        "TrainChallenger",
        "EvaluateAndCompare",
        "ApplyPromotionGates",
        "DeployWhenEnabled",
    } <= names
    steps = {step["Name"]: step for step in definition["Steps"]}
    assert steps["ValidateAndPrepare"]["Arguments"]["StoppingCondition"] == {
        "MaxRuntimeInSeconds": 1200
    }
    assert steps["TrainChallenger"]["Arguments"]["StoppingCondition"] == {
        "MaxRuntimeInSeconds": 1200
    }
    conditions = {step["Name"]: step for step in definition["Steps"] if step["Type"] == "Condition"}
    promotion = conditions["ApplyPromotionGates"]["Arguments"]
    assert len(promotion["Conditions"]) == 4
    assert promotion["IfSteps"][0]["Arguments"]["ModelApprovalStatus"] == "Approved"
    assert promotion["ElseSteps"][0]["Arguments"]["ModelApprovalStatus"] == "Rejected"
    assert {tag["Key"] for tag in promotion["IfSteps"][0]["Arguments"]["Tags"]} >= {
        "project",
        "environment",
    }
    deployment = conditions["DeployWhenEnabled"]["Arguments"]
    assert "ApplyPromotionGates" not in conditions["DeployWhenEnabled"].get(
        "DependsOn", []
    )
    assert deployment["Conditions"][-1]["LeftValue"] == {
        "Get": "Parameters.EnableDeployment"
    }
    assert [step["Name"] for step in deployment["IfSteps"]] == [
        "DeployEndpoint",
        "SmokeTestEndpoint",
    ]


def test_source_bundle_contains_code_but_no_data(tmp_path: Path) -> None:
    from scripts.sagemaker_pipeline import package_source

    archive = package_source(tmp_path / "source.tar.gz")
    with tarfile.open(archive, "r:gz") as source:
        names = source.getnames()

    assert "prepare.py" in names
    assert "train.py" in names
    assert "inference.py" in names
    assert "requirements.txt" in names
    assert any(name.endswith("maintenance_prediction/data/pipeline.py") for name in names)
    assert not any(name.startswith(("data/", "artifacts/", ".git/")) for name in names)
