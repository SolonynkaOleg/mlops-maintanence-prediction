from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from maintenance_prediction.storage.s3 import S3ObjectStore, S3Settings


@pytest.mark.integration
def test_local_minio_immutable_round_trip(tmp_path: Path) -> None:
    if os.getenv("RUN_MINIO_INTEGRATION") != "1":
        pytest.skip("set RUN_MINIO_INTEGRATION=1 with the local Compose stack running")
    settings = S3Settings.from_env()
    store = S3ObjectStore(settings)
    store.ensure_bucket()
    content = b"maintenance-prediction-minio-integration-v1"
    checksum = hashlib.sha256(content).hexdigest()
    local_path = tmp_path / "probe.txt"
    local_path.write_bytes(content)
    key = f"integration/{checksum}/probe.txt"

    assert store.put_file_immutable(local_path, key, checksum) in {"uploaded", "reused"}
    assert store.put_file_immutable(local_path, key, checksum) == "reused"
    assert store.validate(key, checksum)["size"] == len(content)
