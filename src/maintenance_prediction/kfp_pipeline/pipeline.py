"""Pinned KFP v2 component contracts and the coursework pipeline graph."""

from pathlib import Path

from maintenance_prediction.kfp_pipeline import KFP_IMAGE


def build_pipeline(image: str = KFP_IMAGE):
    """Create the DSL graph without contacting a Kubernetes cluster."""
    try:
        from kfp import dsl, kubernetes
    except ImportError as exc:
        raise RuntimeError("install KFP dependencies with `uv sync --group kfp`") from exc

    @dsl.container_component
    def resolve_dataset_component(
        dataset_version: str,
        dataset_version_output: dsl.OutputPath(str),
        raw_uri: dsl.OutputPath(str),
        verification_json: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "resolve", "--dataset-version", dataset_version,
                "--dataset-version-output", dataset_version_output,
                "--raw-uri-output", raw_uri,
                "--verification-output", verification_json,
            ],
        )

    @dsl.container_component
    def process_dataset_component(
        dataset_version: str,
        processed_uri: dsl.OutputPath(str),
        objects_json: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "process", "--dataset-version", dataset_version,
                "--processed-uri-output", processed_uri,
                "--objects-output", objects_json,
            ],
        )

    @dsl.container_component
    def tune_component(
        dataset_version: str,
        tuning_enabled: bool,
        parameters_json: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "tune", "--dataset-version", dataset_version,
                "--enabled", tuning_enabled,
                "--parameters-output", parameters_json,
            ],
        )

    @dsl.container_component
    def train_component(
        dataset_version: str,
        run_key: str,
        parameters_json: str,
        mlflow_run_id: dsl.OutputPath(str),
        model_version: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "train", "--dataset-version", dataset_version,
                "--run-key", run_key,
                "--parameters-json", parameters_json,
                "--run-id-output", mlflow_run_id,
                "--model-version-output", model_version,
            ],
        )

    @dsl.container_component
    def evaluate_component(
        dataset_version: str,
        run_key: str,
        challenger_version: str,
        report_uri: dsl.OutputPath(str),
        approved: dsl.OutputPath(str),
        evaluation_run_id: dsl.OutputPath(str),
        metrics_json: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "evaluate", "--dataset-version", dataset_version,
                "--run-key", run_key,
                "--challenger-version", challenger_version,
                "--report-uri-output", report_uri,
                "--approved-output", approved,
                "--evaluation-run-id-output", evaluation_run_id,
                "--metrics-output", metrics_json,
            ],
        )

    @dsl.container_component
    def promotion_component(
        report_uri: str,
        decision: dsl.OutputPath(str),
        champion_version: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "promote", "--report-uri", report_uri,
                "--decision-output", decision,
                "--champion-version-output", champion_version,
            ],
        )

    @dsl.container_component
    def verify_serving_component(
        champion_version: str,
        serving_version: dsl.OutputPath(str),
        serving_run_id: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "verify-serving", "--champion-version", champion_version,
                "--serving-version-output", serving_version,
                "--serving-run-id-output", serving_run_id,
            ],
        )

    @dsl.container_component
    def smoke_test_component(
        dataset_version: str,
        result_json: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "smoke-test", "--dataset-version", dataset_version,
                "--result-output", result_json,
            ],
        )

    @dsl.container_component
    def summary_component(
        dataset_version: str,
        airflow_run_id: str,
        kfp_run_id: str,
        mlflow_run_id: str,
        registered_model_version: str,
        evaluation_run_id: str,
        metrics_json: str,
        decision: str,
        champion_version: str,
        serving_run_id: str,
        smoke_json: str,
        summary_uri: dsl.OutputPath(str),
    ):
        return dsl.ContainerSpec(
            image=image,
            command=["python", "-m", "maintenance_prediction.kfp_pipeline.component_runner"],
            args=[
                "summary",
                "--dataset-version", dataset_version,
                "--airflow-run-id", airflow_run_id,
                "--kfp-run-id", kfp_run_id,
                "--mlflow-run-id", mlflow_run_id,
                "--registered-model-version", registered_model_version,
                "--evaluation-run-id", evaluation_run_id,
                "--metrics-json", metrics_json,
                "--decision", decision,
                "--champion-version", champion_version,
                "--serving-run-id", serving_run_id,
                "--smoke-json", smoke_json,
                "--summary-uri-output", summary_uri,
            ],
        )

    secret_mapping = {
        "access-key": "S3_ACCESS_KEY",
        "secret-key": "S3_SECRET_KEY",
    }
    config_mapping = {
        "s3-endpoint-url": "S3_ENDPOINT_URL",
        "s3-bucket": "S3_BUCKET",
        "s3-region": "S3_REGION",
        "mlflow-tracking-uri": "MLFLOW_TRACKING_URI",
        "mlflow-experiment-name": "MLFLOW_EXPERIMENT_NAME",
        "mlflow-registered-model-name": "MLFLOW_REGISTERED_MODEL_NAME",
        "prediction-api-url": "PREDICTION_API_URL",
        "prediction-horizon": "CMAPSS_HORIZON",
        "train-ratio": "CMAPSS_TRAIN_RATIO",
        "validation-ratio": "CMAPSS_VALIDATION_RATIO",
        "test-ratio": "CMAPSS_TEST_RATIO",
        "simulation-ratio": "CMAPSS_SIMULATION_RATIO",
        "random-seed": "CMAPSS_RANDOM_SEED",
        "minimum-pr-auc-improvement": "PROMOTION_MIN_PR_AUC_IMPROVEMENT",
        "maximum-recall-drop": "PROMOTION_MAX_RECALL_DROP",
        "serving-refresh-timeout-seconds": "SERVING_REFRESH_TIMEOUT_SECONDS",
    }

    def configure(task, *, training: bool = False):
        kubernetes.use_secret_as_env(
            task,
            secret_name="maintenance-runtime-secrets",
            secret_key_to_env=secret_mapping,
        )
        kubernetes.use_config_map_as_env(
            task,
            config_map_name="maintenance-runtime",
            config_map_key_to_env=config_mapping,
        )
        if training:
            return (
                task.set_cpu_request("500m").set_cpu_limit("2")
                .set_memory_request("1Gi").set_memory_limit("3Gi")
            )
        return (
            task.set_cpu_request("100m").set_cpu_limit("1")
            .set_memory_request("256Mi").set_memory_limit("1Gi")
        )

    @dsl.pipeline(
        name="maintenance-prediction-kfp",
        description="Local C-MAPSS challenger training and governed promotion",
    )
    def maintenance_pipeline(
        dataset_version: str,
        airflow_run_id: str,
        tuning_enabled: bool = False,
    ):
        resolved = configure(resolve_dataset_component(dataset_version=dataset_version))
        processed = configure(
            process_dataset_component(dataset_version=resolved.outputs["dataset_version_output"])
        )
        tuned = configure(
            tune_component(
                dataset_version=resolved.outputs["dataset_version_output"],
                tuning_enabled=tuning_enabled,
            ),
            training=True,
        )
        tuned.after(processed)
        trained = configure(
            train_component(
                dataset_version=resolved.outputs["dataset_version_output"],
                run_key=airflow_run_id,
                parameters_json=tuned.outputs["parameters_json"],
            ),
            training=True,
        )
        evaluated = configure(
            evaluate_component(
                dataset_version=resolved.outputs["dataset_version_output"],
                run_key=airflow_run_id,
                challenger_version=trained.outputs["model_version"],
            ),
            training=True,
        )
        decision = configure(
            promotion_component(report_uri=evaluated.outputs["report_uri"])
        )
        serving = configure(
            verify_serving_component(
                champion_version=decision.outputs["champion_version"]
            )
        )
        smoke = configure(
            smoke_test_component(
                dataset_version=resolved.outputs["dataset_version_output"]
            )
        )
        smoke.after(serving)
        configure(
            summary_component(
                dataset_version=resolved.outputs["dataset_version_output"],
                airflow_run_id=airflow_run_id,
                kfp_run_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
                mlflow_run_id=trained.outputs["mlflow_run_id"],
                registered_model_version=trained.outputs["model_version"],
                evaluation_run_id=evaluated.outputs["evaluation_run_id"],
                metrics_json=evaluated.outputs["metrics_json"],
                decision=decision.outputs["decision"],
                champion_version=decision.outputs["champion_version"],
                serving_run_id=serving.outputs["serving_run_id"],
                smoke_json=smoke.outputs["result_json"],
            )
        )

    return maintenance_pipeline


def compile_pipeline(output: Path, image: str = KFP_IMAGE) -> Path:
    from kfp import compiler

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=build_pipeline(image), package_path=str(output)
    )
    return output
