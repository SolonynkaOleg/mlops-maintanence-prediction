"""One retry-safe end-to-end C-MAPSS ML pipeline using application services."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from airflow.sdk import dag, get_current_context, task

from maintenance_prediction.orchestration.ingestion import (
    IngestionConfig,
    ingest_source_files,
    prepare_versioned_dataset,
    storage_from_env,
    upload_processed_artifacts,
    validate_uploaded_objects,
)
from maintenance_prediction.orchestration.ml_pipeline import (
    apply_promotion_decision,
    compare_models_idempotent,
    materialize_processed_artifacts,
    run_inference_smoke_test,
    run_parameter_selection,
    safe_run_version,
    save_pipeline_summary,
    train_challenger_idempotent,
    verify_serving_champion,
)

TASK_DEFAULTS = {"retries": 2, "retry_delay": timedelta(seconds=10)}


@dag(
    dag_id="cmapss_end_to_end_ml_pipeline",
    description="Ingest, train, govern, refresh serving, and smoke-test C-MAPSS",
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args=TASK_DEFAULTS,
    max_active_runs=1,
    tags=["cmapss", "mlflow", "end-to-end"],
)
def cmapss_end_to_end_ml_pipeline():
    @task
    def ingest_source() -> dict[str, object]:
        return ingest_source_files(IngestionConfig.from_env(), storage_from_env())

    @task
    def validate_and_prepare(source: dict[str, object]) -> dict[str, object]:
        return prepare_versioned_dataset(source, IngestionConfig.from_env())

    @task
    def store_processed_artifacts(prepared: dict[str, object]) -> dict[str, object]:
        return upload_processed_artifacts(prepared, storage_from_env())

    @task
    def validate_stored_dataset(
        source: dict[str, object], stored: dict[str, object]
    ) -> dict[str, object]:
        result = validate_uploaded_objects(source, stored, storage_from_env())
        return {
            "dataset_version": result["dataset_version"],
            "bucket": result["bucket"],
            "objects": result["objects"],
        }

    @task
    def materialize_training_inputs(validation: dict[str, object]) -> dict[str, object]:
        return materialize_processed_artifacts(
            str(validation["dataset_version"]),
            IngestionConfig.from_env(),
            storage_from_env(),
        )

    @task
    def select_challenger_parameters(materialized: dict[str, object]) -> dict[str, object]:
        return run_parameter_selection(Path(str(materialized["processed_dir"])))

    @task
    def train_and_register_challenger(
        materialized: dict[str, object], search: dict[str, object]
    ) -> dict[str, str]:
        context = get_current_context()
        run_id = str(context["run_id"])
        work_dir = IngestionConfig.from_env().work_dir
        return train_challenger_idempotent(
            Path(str(materialized["processed_dir"])),
            work_dir / "models" / safe_run_version(run_id),
            str(materialized["dataset_version"]),
            run_id,
            dict(search["parameters"]),
        )

    @task
    def compare_with_champion(
        materialized: dict[str, object], training: dict[str, str]
    ) -> dict[str, object]:
        run_id = str(get_current_context()["run_id"])
        report_path = (
            IngestionConfig.from_env().work_dir
            / "evaluations"
            / safe_run_version(run_id)
            / "comparison.json"
        )
        report = compare_models_idempotent(
            Path(str(materialized["processed_dir"])),
            report_path,
            training["registered_model_version"],
        )
        return {
            "report_path": str(report_path),
            "approved": bool(report["approved_for_promotion"]),
            "evaluation_run_id": str(report["evaluation_run_id"]),
            "champion_version": str(report["champion"]["version"]),
            "challenger_version": str(report["challenger"]["version"]),
            "gates": report["gates"],
        }

    @task
    def promote_or_reject(comparison: dict[str, object]) -> dict[str, str]:
        return apply_promotion_decision(Path(str(comparison["report_path"])))

    @task
    def verify_serving(decision: dict[str, str]) -> dict[str, str]:
        import os

        return verify_serving_champion(
            decision["champion_version"],
            os.getenv("PREDICTION_API_URL", "http://load-balancer:8080"),
            float(os.getenv("SERVING_REFRESH_TIMEOUT_SECONDS", "120")),
        )

    @task
    def inference_smoke_test(
        materialized: dict[str, object], serving: dict[str, str]
    ) -> dict[str, object]:
        import os

        result = run_inference_smoke_test(
            Path(str(materialized["processed_dir"])),
            os.getenv("PREDICTION_API_URL", "http://load-balancer:8080"),
        )
        if str(result["mlflow_model_version"]) != serving["mlflow_model_version"]:
            raise RuntimeError("smoke test used a different serving model version")
        return result

    @task
    def save_summary(
        validation: dict[str, object],
        search: dict[str, object],
        training: dict[str, str],
        comparison: dict[str, object],
        decision: dict[str, str],
        serving: dict[str, str],
        smoke: dict[str, object],
    ) -> dict[str, object]:
        run_id = str(get_current_context()["run_id"])
        summary = {
            "summary_version": 1,
            "dataset_version": validation["dataset_version"],
            "airflow_run_id": run_id,
            "mlflow_run_id": training["run_id"],
            "registered_model_version": training["registered_model_version"],
            "promotion_decision": decision["decision"],
            "final_champion_version": decision["champion_version"],
            "serving_model_version": serving["mlflow_model_version"],
            "serving_run_id": serving["mlflow_run_id"],
            "evaluation_run_id": comparison["evaluation_run_id"],
            "hyperparameter_search": search,
            "promotion_gates": comparison["gates"],
            "inference_smoke_test": smoke,
            "stages": {
                "ingestion": "passed",
                "validation_and_preparation": "passed",
                "processed_storage": "passed",
                "challenger_training_and_registration": "passed",
                "champion_comparison": "passed",
                "promotion": decision["decision"],
                "serving_verification": "passed",
                "inference_smoke_test": "passed",
            },
        }
        return save_pipeline_summary(summary, storage_from_env())

    source = ingest_source()
    prepared = validate_and_prepare(source)
    stored = store_processed_artifacts(prepared)
    validated = validate_stored_dataset(source, stored)
    materialized = materialize_training_inputs(validated)
    search = select_challenger_parameters(materialized)
    training = train_and_register_challenger(materialized, search)
    comparison = compare_with_champion(materialized, training)
    decision = promote_or_reject(comparison)
    serving = verify_serving(decision)
    smoke = inference_smoke_test(materialized, serving)
    save_summary(validated, search, training, comparison, decision, serving, smoke)


cmapss_end_to_end_ml_pipeline()
