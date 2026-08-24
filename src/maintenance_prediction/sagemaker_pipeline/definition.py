"""Dependency-light configuration and blueprint for the SageMaker workflow."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from maintenance_prediction.training.governance import PromotionRules

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,62}$")


@dataclass(frozen=True)
class SageMakerPipelineConfig:
    """Values needed while compiling a pipeline; runtime values stay parameters."""

    role_arn: str
    code_s3_uri: str = "s3://replace-me/code/sourcedir.tar.gz"
    region: str = "eu-central-1"
    pipeline_name: str = "maintenance-prediction"
    project: str = "maintenance-prediction"
    environment: str = "dev"
    sklearn_framework_version: str = "1.4-2"
    enable_tuning: bool = False
    tuning_max_jobs: int = 4
    tuning_parallel_jobs: int = 2
    processing_max_runtime_seconds: int = 1200
    training_max_runtime_seconds: int = 1200
    local_mode: bool = False
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for label, value in (
            ("pipeline_name", self.pipeline_name),
            ("project", self.project),
            ("environment", self.environment),
        ):
            if not SAFE_NAME.fullmatch(value):
                raise ValueError(f"{label} must contain only letters, numbers and hyphens")
        if not self.role_arn.startswith("arn:aws:iam::"):
            raise ValueError("role_arn must be an AWS IAM role ARN")
        if not self.code_s3_uri.startswith("s3://") or not self.code_s3_uri.endswith(
            "/sourcedir.tar.gz"
        ):
            raise ValueError("code_s3_uri must be an S3 URI ending in sourcedir.tar.gz")
        if self.tuning_max_jobs <= 0 or self.tuning_parallel_jobs <= 0:
            raise ValueError("tuning job counts must be positive")
        if self.tuning_parallel_jobs > self.tuning_max_jobs:
            raise ValueError("tuning_parallel_jobs cannot exceed tuning_max_jobs")
        if self.processing_max_runtime_seconds <= 0:
            raise ValueError("processing_max_runtime_seconds must be positive")
        if self.training_max_runtime_seconds <= 0:
            raise ValueError("training_max_runtime_seconds must be positive")
        if self.local_mode and self.enable_tuning:
            raise ValueError("SageMaker Pipeline Local Mode does not support TuningStep")

    @property
    def resource_tags(self) -> list[dict[str, str]]:
        values = {
            "project": self.project,
            "environment": self.environment,
            "managed-by": "sagemaker-pipelines",
            **self.tags,
        }
        return [{"Key": key, "Value": value} for key, value in sorted(values.items())]

    def parameter_blueprint(self) -> list[dict[str, object]]:
        """Stable public parameter contract, also used by dependency-light tests."""
        return [
            {"name": "S3Bucket", "type": "String"},
            {"name": "RawPrefix", "type": "String", "default": "raw"},
            {"name": "ProcessedPrefix", "type": "String", "default": "processed"},
            {"name": "ModelPrefix", "type": "String", "default": "models"},
            {"name": "SummaryPrefix", "type": "String", "default": "pipeline-runs"},
            {"name": "FrameworkImageUri", "type": "String"},
            {"name": "DatasetVersion", "type": "String"},
            {"name": "PredictionHorizon", "type": "Integer", "default": 30},
            {
                "name": "ProcessingInstanceType",
                "type": "String",
                "default": "ml.m5.large",
            },
            {
                "name": "TrainingInstanceType",
                "type": "String",
                "default": "ml.m5.large",
            },
            {
                "name": "InferenceInstanceType",
                "type": "String",
                "default": "ml.m5.large",
            },
            {
                "name": "UseServerlessInference",
                "type": "Boolean",
                "default": True,
            },
            {
                "name": "ServerlessMemorySizeMB",
                "type": "Integer",
                "default": 2048,
            },
            {
                "name": "ServerlessMaxConcurrency",
                "type": "Integer",
                "default": 1,
            },
            {
                "name": "ModelGroupName",
                "type": "String",
                "default": "maintenance-prediction-dev",
            },
            {
                "name": "EndpointName",
                "type": "String",
                "default": "maintenance-prediction",
            },
            {"name": "EnableDeployment", "type": "Boolean", "default": False},
            {
                "name": "MinimumPRAUCImprovement",
                "type": "Float",
                "default": 0.01,
            },
            {"name": "MaximumRecallDrop", "type": "Float", "default": 0.02},
        ]

    def step_blueprint(self) -> list[dict[str, object]]:
        training_name = "TuneChallenger" if self.enable_tuning else "TrainChallenger"
        steps: list[dict[str, object]] = [
            {"name": "ValidateAndPrepare", "type": "Processing", "depends_on": []},
            {
                "name": training_name,
                "type": "Tuning" if self.enable_tuning else "Training",
                "depends_on": ["ValidateAndPrepare"],
            },
            {
                "name": "EvaluateAndCompare",
                "type": "Processing",
                "depends_on": [training_name],
            },
            {
                "name": "ApplyPromotionGates",
                "type": "Condition",
                "depends_on": ["EvaluateAndCompare"],
                "if_steps": ["RegisterAcceptedModel", "FinalizeAcceptedSummary"],
                "else_steps": ["RegisterRejectedModel", "FinalizeRejectedSummary"],
            },
            {
                "name": "DeployWhenEnabled",
                "type": "Condition",
                "depends_on": ["EvaluateAndCompare"],
                "if_steps": ["DeployEndpoint", "SmokeTestEndpoint"],
                "else_steps": [],
            },
        ]
        if self.local_mode:
            return steps[:4]
        return steps


def promotion_gate_result(
    *,
    champion_pr_auc: float | None,
    challenger_pr_auc: float | None,
    champion_recall: float | None,
    challenger_recall: float | None,
    artifact_loaded: bool,
    inference_smoke_passed: bool,
    minimum_pr_auc_improvement: float = 0.01,
    maximum_recall_drop: float = 0.02,
) -> dict[str, object]:
    """Evaluate exactly the same promotion policy used by local MLflow."""
    gates = PromotionRules(
        minimum_pr_auc_improvement=minimum_pr_auc_improvement,
        maximum_recall_drop=maximum_recall_drop,
    ).evaluate(
        champion_pr_auc=champion_pr_auc,
        challenger_pr_auc=challenger_pr_auc,
        champion_recall=champion_recall,
        challenger_recall=challenger_recall,
        artifact_loaded=artifact_loaded,
        inference_smoke_passed=inference_smoke_passed,
    )
    return {
        "approved": all(bool(gate["passed"]) for gate in gates.values()),
        "gates": gates,
    }
