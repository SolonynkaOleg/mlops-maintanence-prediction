from __future__ import annotations

import io
from pathlib import Path

from botocore.exceptions import ClientError

from maintenance_prediction.orchestration.ingestion import (
    IngestionConfig,
    ingest_source_files,
    prepare_versioned_dataset,
    upload_processed_artifacts,
    validate_uploaded_objects,
)
from maintenance_prediction.storage.s3 import S3ObjectStore, S3Settings


def _not_found(operation: str) -> ClientError:
    return ClientError({"Error": {"Code": "404", "Message": "not found"}}, operation)


class FakePaginator:
    def __init__(self, client: "FakeS3Client") -> None:
        self.client = client

    def paginate(self, Bucket: str, Prefix: str):
        yield {
            "Contents": [
                {"Key": key}
                for (bucket, key) in self.client.objects
                if bucket == Bucket and key.startswith(Prefix)
            ]
        }


class FakeS3Client:
    def __init__(self) -> None:
        self.buckets: set[str] = set()
        self.objects: dict[tuple[str, str], dict[str, object]] = {}

    def head_bucket(self, Bucket: str):
        if Bucket not in self.buckets:
            raise _not_found("HeadBucket")
        return {}

    def create_bucket(self, Bucket: str):
        self.buckets.add(Bucket)
        return {}

    def head_object(self, Bucket: str, Key: str):
        if (Bucket, Key) not in self.objects:
            raise _not_found("HeadObject")
        record = self.objects[(Bucket, Key)]
        return {
            "ContentLength": len(record["Body"]),
            "Metadata": record["Metadata"],
        }

    def put_object(self, Bucket: str, Key: str, Body, ContentType: str, Metadata):
        self.objects[(Bucket, Key)] = {"Body": Body.read(), "Metadata": Metadata}
        return {}

    def get_object(self, Bucket: str, Key: str):
        if (Bucket, Key) not in self.objects:
            raise _not_found("GetObject")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)]["Body"])}

    def get_paginator(self, operation: str):
        assert operation == "list_objects_v2"
        return FakePaginator(self)


def telemetry_row(unit_id: int, cycle: int) -> str:
    values = [f"{number / 10:.1f}" for number in range(1, 25)]
    return " ".join([str(unit_id), str(cycle), *values])


def populate_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True)
    rows = [
        telemetry_row(unit_id, cycle)
        for unit_id in (1, 2)
        for cycle in (1, 2, 3, 4)
    ]
    for split in ("train", "test"):
        (raw_dir / f"{split}_FD001.txt").write_text(
            "\n".join(rows), encoding="utf-8"
        )
    (raw_dir / "RUL_FD001.txt").write_text("0\n0\n", encoding="utf-8")


def test_ingestion_tasks_are_idempotent_and_validate_every_object(tmp_path: Path) -> None:
    config = IngestionConfig(work_dir=tmp_path, horizon=2, seed=11)
    populate_raw(config.work_dir / "raw")
    client = FakeS3Client()
    store = S3ObjectStore(
        S3Settings("http://s3.local", "access", "secret", "coursework"), client
    )

    def unexpected_download(_url: str, _destination: Path) -> None:
        raise AssertionError("complete local source files must be reused")

    first_source = ingest_source_files(config, store, unexpected_download)
    second_source = ingest_source_files(config, store, unexpected_download)
    assert first_source["dataset_version"] == second_source["dataset_version"]
    assert {item["action"] for item in first_source["objects"]} == {"uploaded"}
    assert {item["action"] for item in second_source["objects"]} == {"reused"}

    prepared = prepare_versioned_dataset(first_source, config)
    first_processed = upload_processed_artifacts(prepared, store)
    (Path(str(prepared["processed_dir"])) / "train.parquet").write_bytes(
        b"serializer-byte-drift"
    )
    second_processed = upload_processed_artifacts(prepared, store)
    assert {item["action"] for item in first_processed["objects"]} == {"uploaded"}
    assert {item["action"] for item in second_processed["objects"]} == {"reused"}

    report = validate_uploaded_objects(first_source, first_processed, store)
    version = str(report["dataset_version"])
    assert report["bucket"] == "coursework"
    assert len(report["objects"]) == 8
    assert all(item["sha256"] for item in report["objects"])
    assert store.list_keys() == [
        f"processed/{version}/manifest.json",
        f"processed/{version}/simulation.parquet",
        f"processed/{version}/test.parquet",
        f"processed/{version}/train.parquet",
        f"processed/{version}/validation.parquet",
        f"raw/{version}/RUL_FD001.txt",
        f"raw/{version}/test_FD001.txt",
        f"raw/{version}/train_FD001.txt",
    ]
