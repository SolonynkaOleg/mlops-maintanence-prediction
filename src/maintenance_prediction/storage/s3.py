"""S3-compatible immutable object storage used by local and cloud deployments."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ObjectStorageError(RuntimeError):
    """Raised for actionable S3 storage failures."""


class ObjectConflictError(ObjectStorageError):
    """Raised when an immutable object key already contains different bytes."""


@dataclass(frozen=True)
class S3Settings:
    endpoint_url: str
    access_key: str
    secret_key: str
    bucket: str
    region: str = "us-east-1"

    @classmethod
    def from_env(cls) -> "S3Settings":
        values = {
            "endpoint_url": os.getenv("S3_ENDPOINT_URL", ""),
            "access_key": os.getenv("S3_ACCESS_KEY", ""),
            "secret_key": os.getenv("S3_SECRET_KEY", ""),
            "bucket": os.getenv("S3_BUCKET", ""),
            "region": os.getenv("S3_REGION", "us-east-1"),
        }
        missing = [name for name in ("endpoint_url", "access_key", "secret_key", "bucket") if not values[name]]
        if missing:
            raise ObjectStorageError(
                "missing object-storage environment value(s): " + ", ".join(missing)
            )
        return cls(**values)


def _safe_version(version: str) -> str:
    if not VERSION_PATTERN.fullmatch(version):
        raise ObjectStorageError(f"unsafe object version: {version!r}")
    return version


def _safe_filename(filename: str) -> str:
    path = PurePosixPath(filename.replace("\\", "/"))
    if path.name != filename or path.is_absolute() or ".." in path.parts:
        raise ObjectStorageError(f"unsafe object filename: {filename!r}")
    return filename


def raw_object_key(dataset_version: str, filename: str) -> str:
    return f"raw/{_safe_version(dataset_version)}/{_safe_filename(filename)}"


def processed_object_key(dataset_version: str, filename: str) -> str:
    return f"processed/{_safe_version(dataset_version)}/{_safe_filename(filename)}"


def model_object_key(model_version: str, filename: str) -> str:
    return f"models/{_safe_version(model_version)}/{_safe_filename(filename)}"


def pipeline_summary_object_key(dataset_version: str, run_version: str) -> str:
    return (
        f"pipeline-runs/{_safe_version(dataset_version)}/"
        f"{_safe_version(run_version)}/summary.json"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class S3ObjectStore:
    """Small S3 API abstraction with immutable, checksum-verified writes."""

    def __init__(self, settings: S3Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client or boto3.client(
            "s3",
            endpoint_url=settings.endpoint_url,
            aws_access_key_id=settings.access_key,
            aws_secret_access_key=settings.secret_key,
            region_name=settings.region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

    def ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.settings.bucket)
            return
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code not in {"404", "NoSuchBucket", "NotFound"}:
                raise ObjectStorageError(
                    f"could not inspect bucket {self.settings.bucket!r}: {code}"
                ) from exc
        try:
            arguments: dict[str, object] = {"Bucket": self.settings.bucket}
            if self.settings.region != "us-east-1":
                arguments["CreateBucketConfiguration"] = {
                    "LocationConstraint": self.settings.region
                }
            self.client.create_bucket(**arguments)
        except ClientError as exc:
            raise ObjectStorageError(
                f"could not create bucket {self.settings.bucket!r}"
            ) from exc

    def head(self, key: str) -> dict[str, Any] | None:
        try:
            return self.client.head_object(Bucket=self.settings.bucket, Key=key)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise ObjectStorageError(f"could not inspect s3://{self.settings.bucket}/{key}") from exc

    def put_file_immutable(
        self, local_path: Path, key: str, expected_checksum: str | None = None
    ) -> str:
        """Upload once, reuse identical bytes, and reject a conflicting key."""
        local_path = Path(local_path)
        checksum = file_sha256(local_path)
        if expected_checksum is not None and checksum != expected_checksum:
            raise ObjectStorageError(
                f"local checksum mismatch before upload: {local_path}"
            )
        existing = self.head(key)
        if existing is not None:
            remote_checksum = existing.get("Metadata", {}).get("sha256")
            remote_size = existing.get("ContentLength")
            if remote_checksum == checksum and remote_size == local_path.stat().st_size:
                return "reused"
            raise ObjectConflictError(
                f"immutable object already exists with different content: "
                f"s3://{self.settings.bucket}/{key}"
            )

        content_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
        try:
            with local_path.open("rb") as source:
                self.client.put_object(
                    Bucket=self.settings.bucket,
                    Key=key,
                    Body=source,
                    ContentType=content_type,
                    Metadata={"sha256": checksum},
                )
        except (ClientError, OSError) as exc:
            raise ObjectStorageError(
                f"could not upload s3://{self.settings.bucket}/{key}"
            ) from exc
        self.validate(key, checksum)
        return "uploaded"

    def checksum(self, key: str) -> str:
        try:
            response = self.client.get_object(Bucket=self.settings.bucket, Key=key)
            body = response["Body"]
            digest = hashlib.sha256()
            for chunk in iter(lambda: body.read(1024 * 1024), b""):
                digest.update(chunk)
            body.close()
            return digest.hexdigest()
        except (ClientError, OSError, KeyError) as exc:
            raise ObjectStorageError(
                f"could not checksum s3://{self.settings.bucket}/{key}"
            ) from exc

    def read_bytes(self, key: str) -> bytes:
        """Read an object through the generic S3 API."""
        try:
            response = self.client.get_object(Bucket=self.settings.bucket, Key=key)
            body = response["Body"]
            payload = body.read()
            body.close()
            return payload
        except (ClientError, OSError, KeyError) as exc:
            raise ObjectStorageError(
                f"could not read s3://{self.settings.bucket}/{key}"
            ) from exc

    def validate(self, key: str, expected_checksum: str) -> dict[str, object]:
        actual_checksum = self.checksum(key)
        if actual_checksum != expected_checksum:
            raise ObjectStorageError(
                f"uploaded object checksum mismatch: s3://{self.settings.bucket}/{key}"
            )
        metadata = self.head(key)
        if metadata is None or metadata.get("Metadata", {}).get("sha256") != expected_checksum:
            raise ObjectStorageError(
                f"uploaded object checksum metadata is invalid: "
                f"s3://{self.settings.bucket}/{key}"
            )
        return {
            "key": key,
            "sha256": actual_checksum,
            "size": int(metadata["ContentLength"]),
        }

    def list_keys(self, prefix: str = "") -> list[str]:
        keys: list[str] = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.settings.bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return sorted(keys)
