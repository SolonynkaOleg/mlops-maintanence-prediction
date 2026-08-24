"""Airflow DAG for immutable C-MAPSS ingestion into S3-compatible storage."""

from __future__ import annotations

from datetime import datetime

from airflow.sdk import dag, get_current_context, task

from maintenance_prediction.orchestration.ingestion import (
    IngestionConfig,
    ingest_source_files,
    prepare_versioned_dataset,
    storage_from_env,
    upload_processed_artifacts,
    validate_uploaded_objects,
)
from maintenance_prediction.kfp_pipeline.trigger import trigger_kfp_pipeline


@dag(
    dag_id="cmapss_dataset_ingestion",
    description="Ingest, prepare, and version NASA C-MAPSS FD001 in S3 storage",
    schedule=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["cmapss", "dataset", "ingestion"],
)
def cmapss_dataset_ingestion():
    @task
    def ingest_source() -> dict[str, object]:
        return ingest_source_files(IngestionConfig.from_env(), storage_from_env())

    @task
    def prepare(source_result: dict[str, object]) -> dict[str, object]:
        return prepare_versioned_dataset(source_result, IngestionConfig.from_env())

    @task
    def upload(preparation_result: dict[str, object]) -> dict[str, object]:
        return upload_processed_artifacts(preparation_result, storage_from_env())

    @task
    def validate(
        source_result: dict[str, object], processed_result: dict[str, object]
    ) -> dict[str, object]:
        result = validate_uploaded_objects(
            source_result, processed_result, storage_from_env()
        )
        print(f"Verified dataset {result['dataset_version']} in bucket {result['bucket']}")
        for item in result["objects"]:
            print(f"{item['key']} sha256={item['sha256']} size={item['size']}")
        return result

    source = ingest_source()
    prepared = prepare(source)
    uploaded = upload(prepared)
    validated = validate(source, uploaded)

    @task
    def trigger_kubeflow(validation: dict[str, object]) -> dict[str, str]:
        context = get_current_context()
        return trigger_kfp_pipeline(
            str(validation["dataset_version"]),
            str(context["run_id"]),
            storage_from_env(),
        )

    trigger_kubeflow(validated)


cmapss_dataset_ingestion()
