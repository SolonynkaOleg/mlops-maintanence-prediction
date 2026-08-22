from __future__ import annotations

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest


pytestmark = pytest.mark.integration


def _request(url: str, payload: dict[str, object] | None = None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Connection": "close"},
    )
    return urllib.request.urlopen(request, timeout=30)


@pytest.mark.skipif(
    os.getenv("RUN_LOAD_BALANCER_INTEGRATION") != "1",
    reason="set RUN_LOAD_BALANCER_INTEGRATION=1 with the scaled stack running",
)
def test_predictions_are_distributed_across_ready_replicas() -> None:
    base_url = os.getenv("LOAD_BALANCER_URL", "http://localhost:8000").rstrip("/")
    with _request(f"{base_url}/health/ready") as ready:
        assert ready.status == 200
    with _request(f"{base_url}/model-info") as response:
        info = json.loads(response.read())

    data_path = Path(__file__).resolve().parents[2] / "data/processed/test.parquet"
    frame = pd.read_parquet(data_path, columns=info["expected_features"])
    record = {}
    for feature in info["expected_features"]:
        value = frame.iloc[0][feature]
        record[feature] = (
            None
            if pd.isna(value)
            else value.item() if hasattr(value, "item") else value
        )

    def predict(_: int) -> tuple[int, str]:
        with _request(f"{base_url}/predict", record) as response:
            response.read()
            return response.status, response.headers["X-Instance-ID"]

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(predict, range(36)))

    assert all(status == 200 for status, _ in results)
    assert len({instance for _, instance in results}) >= 2
