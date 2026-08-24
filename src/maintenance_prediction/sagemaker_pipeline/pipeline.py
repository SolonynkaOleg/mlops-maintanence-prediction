"""Compile the managed or Local Mode SageMaker Pipeline without executing it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import boto3

from maintenance_prediction.sagemaker_pipeline.definition import SageMakerPipelineConfig


@dataclass(frozen=True)
class BuiltSageMakerPipeline:
    pipeline: Any
    parameters: dict[str, Any]
    config: SageMakerPipelineConfig

    def definition(self) -> str:
        return str(self.pipeline.definition())


def _s3_uri(bucket: Any, *parts: Any) -> Any:
    from sagemaker.workflow.functions import Join

    return Join(on="/", values=["s3:/", bucket, *parts])


def build_pipeline(
    config: SageMakerPipelineConfig,
    *,
    boto_session: Any | None = None,
) -> BuiltSageMakerPipeline:
    """Build a pipeline graph only; this function never upserts or starts jobs."""
    try:
        from sagemaker.inputs import TrainingInput
        from sagemaker.estimator import Estimator
        from sagemaker.model import Model
        from sagemaker.model_metrics import MetricsSource, ModelMetrics
        from sagemaker.processing import Processor, ProcessingInput, ProcessingOutput
        from sagemaker.tuner import HyperparameterTuner, IntegerParameter
        from sagemaker.workflow.condition_step import ConditionStep
        from sagemaker.workflow.conditions import ConditionEquals
        from sagemaker.workflow.execution_variables import ExecutionVariables
        from sagemaker.workflow.functions import JsonGet
        from sagemaker.workflow.model_step import ModelStep
        from sagemaker.workflow.parameters import (
            ParameterBoolean,
            ParameterFloat,
            ParameterInteger,
            ParameterString,
        )
        from sagemaker.workflow.pipeline import Pipeline
        from sagemaker.workflow.pipeline_context import LocalPipelineSession, PipelineSession
        from sagemaker.workflow.properties import PropertyFile
        from sagemaker.workflow.steps import ProcessingStep, TrainingStep, TuningStep
    except ImportError as exc:
        raise RuntimeError(
            "SageMaker SDK is required; install with `uv sync --group aws`"
        ) from exc

    boto_session = boto_session or boto3.Session(region_name=config.region)
    if config.local_mode:
        pipeline_session = LocalPipelineSession(boto_session=boto_session)
    else:
        pipeline_session = PipelineSession(
            boto_session=boto_session,
            sagemaker_config={
                "SchemaVersion": "1.0",
                "SageMaker": {
                    "PythonSDK": {"Modules": {"TelemetryOptOut": True}}
                },
            },
        )

    parameters: dict[str, Any] = {
        "S3Bucket": ParameterString("S3Bucket"),
        "RawPrefix": ParameterString("RawPrefix", default_value="raw"),
        "ProcessedPrefix": ParameterString("ProcessedPrefix", default_value="processed"),
        "ModelPrefix": ParameterString("ModelPrefix", default_value="models"),
        "SummaryPrefix": ParameterString("SummaryPrefix", default_value="pipeline-runs"),
        "FrameworkImageUri": ParameterString("FrameworkImageUri"),
        "DatasetVersion": ParameterString("DatasetVersion"),
        "PredictionHorizon": ParameterInteger("PredictionHorizon", default_value=30),
        "ProcessingInstanceType": ParameterString(
            "ProcessingInstanceType", default_value="ml.m5.large"
        ),
        "TrainingInstanceType": ParameterString(
            "TrainingInstanceType", default_value="ml.m5.large"
        ),
        "InferenceInstanceType": ParameterString(
            "InferenceInstanceType", default_value="ml.m5.large"
        ),
        "UseServerlessInference": ParameterBoolean(
            "UseServerlessInference", default_value=True
        ),
        "ServerlessMemorySizeMB": ParameterInteger(
            "ServerlessMemorySizeMB", default_value=2048
        ),
        "ServerlessMaxConcurrency": ParameterInteger(
            "ServerlessMaxConcurrency", default_value=1
        ),
        "ModelGroupName": ParameterString(
            "ModelGroupName", default_value="maintenance-prediction-dev"
        ),
        "EndpointName": ParameterString(
            "EndpointName", default_value="maintenance-prediction"
        ),
        "EnableDeployment": ParameterBoolean("EnableDeployment", default_value=False),
        "MinimumPRAUCImprovement": ParameterFloat(
            "MinimumPRAUCImprovement", default_value=0.01
        ),
        "MaximumRecallDrop": ParameterFloat("MaximumRecallDrop", default_value=0.02),
    }
    bucket = parameters["S3Bucket"]
    dataset_version = parameters["DatasetVersion"]
    code_uri = config.code_s3_uri
    raw_uri = _s3_uri(bucket, parameters["RawPrefix"], dataset_version)
    processed_uri = _s3_uri(bucket, parameters["ProcessedPrefix"], dataset_version)
    model_uri = _s3_uri(bucket, parameters["ModelPrefix"], dataset_version)
    execution_summary_uri = _s3_uri(
        bucket,
        parameters["SummaryPrefix"],
        dataset_version,
        ExecutionVariables.PIPELINE_EXECUTION_ID,
    )

    processor = Processor(
        image_uri=parameters["FrameworkImageUri"],
        role=config.role_arn,
        instance_count=1,
        instance_type=parameters["ProcessingInstanceType"],
        entrypoint=["/bin/bash", "-c"],
        sagemaker_session=pipeline_session,
        tags=config.resource_tags,
        base_job_name=f"{config.pipeline_name}-processing",
        max_runtime_in_seconds=config.processing_max_runtime_seconds,
    )

    def processing_run(
        script: str,
        *,
        inputs: list[Any] | None = None,
        outputs: list[Any] | None = None,
        arguments: list[Any] | None = None,
    ) -> Any:
        command = (
            "cd /opt/ml/processing/code && "
            "tar -xzf sourcedir.tar.gz && "
            "python3 -m pip install --disable-pip-version-check -q -r requirements.txt && "
            f'exec python3 {script} "$@"'
        )
        return processor.run(
            inputs=[
                ProcessingInput(
                    source=code_uri,
                    destination="/opt/ml/processing/code",
                    input_name="code",
                ),
                *(inputs or []),
            ],
            outputs=outputs,
            arguments=[command, "pipeline", *(arguments or [])],
        )

    prepare_args = processing_run(
        "prepare.py",
        inputs=[
            ProcessingInput(
                source=raw_uri,
                destination="/opt/ml/processing/input/raw",
                input_name="raw",
            )
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output",
                destination=processed_uri,
                output_name="processed",
            )
        ],
        arguments=[
            "--dataset-version",
            dataset_version,
            "--prediction-horizon",
            parameters["PredictionHorizon"].to_string(),
        ],
    )
    prepare_step = ProcessingStep(name="ValidateAndPrepare", step_args=prepare_args)
    processed_output = prepare_step.properties.ProcessingOutputConfig.Outputs[
        "processed"
    ].S3Output.S3Uri

    estimator = Estimator(
        image_uri=parameters["FrameworkImageUri"],
        role=config.role_arn,
        instance_count=1,
        instance_type=parameters["TrainingInstanceType"],
        output_path=model_uri,
        sagemaker_session=pipeline_session,
        tags=config.resource_tags,
        base_job_name=f"{config.pipeline_name}-train",
        max_run=config.training_max_runtime_seconds,
        hyperparameters={
            "sagemaker_program": "train.py",
            "sagemaker_submit_directory": code_uri,
            "sagemaker_container_log_level": 20,
            "sagemaker_region": config.region,
            "dataset-version": dataset_version,
            "seed": 42,
            "n-estimators": 300,
            "min-samples-leaf": 2,
        },
    )
    training_inputs = {
        "processed": TrainingInput(s3_data=processed_output, content_type="application/x-parquet")
    }
    if config.enable_tuning:
        tuner = HyperparameterTuner(
            estimator=estimator,
            objective_metric_name="validation:pr_auc",
            hyperparameter_ranges={
                "n-estimators": IntegerParameter(150, 400),
                "min-samples-leaf": IntegerParameter(1, 5),
            },
            metric_definitions=[
                {"Name": "validation:pr_auc", "Regex": r"validation:pr_auc=([0-9.]+)"}
            ],
            objective_type="Maximize",
            max_jobs=config.tuning_max_jobs,
            max_parallel_jobs=config.tuning_parallel_jobs,
            random_seed=42,
        )
        tune_args = tuner.fit(inputs=training_inputs)
        model_step: Any = TuningStep(name="TuneChallenger", step_args=tune_args)
        candidate_model_data = model_step.get_top_model_s3_uri(
            top_k=0,
            s3_bucket=bucket,
            prefix=_s3_uri(bucket, parameters["ModelPrefix"], "tuning").expr,
        )
    else:
        train_args = estimator.fit(inputs=training_inputs)
        model_step = TrainingStep(name="TrainChallenger", step_args=train_args)
        candidate_model_data = model_step.properties.ModelArtifacts.S3ModelArtifacts

    if config.local_mode:
        pipeline = Pipeline(
            name=config.pipeline_name,
            parameters=list(parameters.values()),
            steps=[prepare_step, model_step],
            sagemaker_session=pipeline_session,
        )
        return BuiltSageMakerPipeline(pipeline, parameters, config)

    evaluation_report = PropertyFile(
        name="CandidateEvaluation",
        output_name="evaluation",
        path="evaluation.json",
    )
    evaluation_args = processing_run(
        "evaluate.py",
        inputs=[
            ProcessingInput(
                source=processed_output,
                destination="/opt/ml/processing/input/data",
                input_name="data",
            ),
            ProcessingInput(
                source=candidate_model_data,
                destination="/opt/ml/processing/input/candidate",
                input_name="candidate",
            ),
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/evaluation",
                destination=execution_summary_uri,
                output_name="evaluation",
            )
        ],
        arguments=[
            "--dataset-version",
            dataset_version,
            "--model-group-name",
            parameters["ModelGroupName"],
            "--minimum-pr-auc-improvement",
            parameters["MinimumPRAUCImprovement"].to_string(),
            "--maximum-recall-drop",
            parameters["MaximumRecallDrop"].to_string(),
            "--deployment-enabled",
            parameters["EnableDeployment"].to_string(),
        ],
    )
    evaluation_step = ProcessingStep(
        name="EvaluateAndCompare",
        step_args=evaluation_args,
        property_files=[evaluation_report],
    )
    evaluation_uri = evaluation_step.properties.ProcessingOutputConfig.Outputs[
        "evaluation"
    ].S3Output.S3Uri
    model_metrics = ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=_s3_uri(evaluation_uri, "evaluation.json"),
            content_type="application/json",
        )
    )
    def registration_step(name: str, approval_status: str) -> Any:
        model = Model(
            image_uri=parameters["FrameworkImageUri"],
            model_data=candidate_model_data,
            role=config.role_arn,
            env={
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
                "SAGEMAKER_REGION": config.region,
            },
            sagemaker_session=pipeline_session,
        )
        register_args = model.register(
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=["ml.m5.large", "ml.m5.xlarge"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=parameters["ModelGroupName"],
            approval_status=approval_status,
            model_metrics=model_metrics,
            customer_metadata_properties={
                "dataset_version": dataset_version,
                "project": config.project,
                "environment": config.environment,
            },
        )
        # Model.register() in SageMaker SDK v2 omits the CreateModelPackage Tags
        # field, even though the service API supports it. Add the same mandatory
        # resource tags to the captured request before ModelStep compiles it.
        register_args.create_model_package_request["Tags"] = config.resource_tags
        return ModelStep(name=name, step_args=register_args)

    accepted_registration = registration_step("RegisterAcceptedModel", "Approved")
    rejected_registration = registration_step("RegisterRejectedModel", "Rejected")

    def summary_step(name: str, registration: Any, approval_status: str) -> Any:
        summary_args = processing_run(
            "finalize.py",
            inputs=[
                ProcessingInput(
                    source=evaluation_uri,
                    destination="/opt/ml/processing/input/evaluation",
                    input_name="evaluation",
                )
            ],
            outputs=[
                ProcessingOutput(
                    source="/opt/ml/processing/summary",
                    destination=execution_summary_uri,
                    output_name="summary",
                )
            ],
            arguments=[
                "--model-package-arn",
                registration.properties.ModelPackageArn,
                "--approval-status",
                approval_status,
            ],
        )
        return ProcessingStep(name=name, step_args=summary_args, depends_on=[registration])

    accepted_summary = summary_step(
        "FinalizeAcceptedSummary", accepted_registration, "Approved"
    )
    rejected_summary = summary_step(
        "FinalizeRejectedSummary", rejected_registration, "Rejected"
    )
    gate_conditions = [
        ConditionEquals(
            left=JsonGet(
                step_name=evaluation_step.name,
                property_file=evaluation_report,
                json_path=f"gates.{gate}.passed",
            ),
            right=True,
        )
        for gate in (
            "minimum_pr_auc_improvement",
            "recall_tolerance",
            "artifact_loading",
            "inference_smoke_test",
        )
    ]
    promotion_step = ConditionStep(
        name="ApplyPromotionGates",
        conditions=gate_conditions,
        if_steps=[accepted_registration, accepted_summary],
        else_steps=[rejected_registration, rejected_summary],
    )

    deploy_args = processing_run(
        "deploy.py",
        arguments=[
            "--model-package-arn",
            accepted_registration.properties.ModelPackageArn,
            "--endpoint-name",
            parameters["EndpointName"],
            "--instance-type",
            parameters["InferenceInstanceType"],
            "--use-serverless",
            parameters["UseServerlessInference"].to_string(),
            "--serverless-memory-size-mb",
            parameters["ServerlessMemorySizeMB"].to_string(),
            "--serverless-max-concurrency",
            parameters["ServerlessMaxConcurrency"].to_string(),
            "--role-arn",
            config.role_arn,
            "--project",
            config.project,
            "--environment",
            config.environment,
        ],
    )
    deploy_step = ProcessingStep(
        name="DeployEndpoint",
        step_args=deploy_args,
        depends_on=[accepted_registration],
    )
    smoke_args = processing_run(
        "smoke_test.py",
        inputs=[
            ProcessingInput(
                source=processed_output,
                destination="/opt/ml/processing/input/data",
                input_name="data",
            )
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/smoke",
                destination=_s3_uri(execution_summary_uri, "smoke"),
                output_name="smoke",
            )
        ],
        arguments=["--endpoint-name", parameters["EndpointName"]],
    )
    smoke_step = ProcessingStep(
        name="SmokeTestEndpoint", step_args=smoke_args, depends_on=[deploy_step]
    )
    deployment_step = ConditionStep(
        name="DeployWhenEnabled",
        conditions=[
            *gate_conditions,
            ConditionEquals(left=parameters["EnableDeployment"], right=True),
        ],
        if_steps=[deploy_step, smoke_step],
        else_steps=[],
    )

    pipeline = Pipeline(
        name=config.pipeline_name,
        parameters=list(parameters.values()),
        steps=[prepare_step, model_step, evaluation_step, promotion_step, deployment_step],
        sagemaker_session=pipeline_session,
    )
    return BuiltSageMakerPipeline(pipeline, parameters, config)
