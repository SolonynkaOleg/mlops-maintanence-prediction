from __future__ import annotations

import io
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from maintenance_prediction.storage.s3 import (
    ObjectConflictError,
    ObjectStorageError,
    S3ObjectStore,
    S3Settings,
    model_object_key,
    processed_object_key,
    raw_object_key,
)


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
        try:
            record = self.objects[(Bucket, Key)]
        except KeyError as exc:
            raise _not_found("HeadObject") from exc
        return {
            "ContentLength": len(record["Body"]),
            "Metadata": record["Metadata"],
        }

    def put_object(
        self,
        Bucket: str,
        Key: str,
        Body,
        ContentType: str,
        Metadata: dict[str, str],
    ):
        self.objects[(Bucket, Key)] = {
            "Body": Body.read(),
            "ContentType": ContentType,
            "Metadata": Metadata,
        }
        return {}

    def get_object(self, Bucket: str, Key: str):
        try:
            body = self.objects[(Bucket, Key)]["Body"]
        except KeyError as exc:
            raise _not_found("GetObject") from exc
        return {"Body": io.BytesIO(body)}

    def get_paginator(self, operation: str):
        assert operation == "list_objects_v2"
        return FakePaginator(self)


@pytest.fixture
def fake_store() -> S3ObjectStore:
    settings = S3Settings(
        endpoint_url="http://s3.local",
        access_key="access",
        secret_key="secret",
        bucket="coursework",
    )
    return S3ObjectStore(settings, FakeS3Client())


def test_versioned_object_paths() -> None:
    version = "a" * 64
    assert raw_object_key(version, "train_FD001.txt") == (
        f"raw/{version}/train_FD001.txt"
    )
    assert processed_object_key(version, "train.parquet") == (
        f"processed/{version}/train.parquet"
    )
    assert model_object_key("baseline-v1", "model.joblib") == (
        "models/baseline-v1/model.joblib"
    )
    with pytest.raises(ObjectStorageError, match="unsafe"):
        raw_object_key(version, "../secret.txt")


def test_immutable_upload_reuses_identical_content_and_rejects_conflict(
    fake_store: S3ObjectStore, tmp_path: Path
) -> None:
    fake_store.ensure_bucket()
    path = tmp_path / "artifact.txt"
    path.write_text("same bytes", encoding="utf-8")
    key = processed_object_key("v1", path.name)

    assert fake_store.put_file_immutable(path, key) == "uploaded"
    assert fake_store.put_file_immutable(path, key) == "reused"
    path.write_text("different bytes", encoding="utf-8")

    with pytest.raises(ObjectConflictError, match="different content"):
        fake_store.put_file_immutable(path, key)


def test_read_bytes_uses_object_storage_abstraction(fake_store: S3ObjectStore) -> None:
    fake_store.ensure_bucket()
    fake_store.client.objects[(fake_store.settings.bucket, "processed/v/data.bin")] = {
        "Body": b"simulation",
        "Metadata": {},
    }

    assert fake_store.read_bytes("processed/v/data.bin") == b"simulation"
