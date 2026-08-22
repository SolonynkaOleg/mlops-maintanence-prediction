"""Small concurrent load test for the public prediction endpoint."""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class RequestResult:
    status: int
    latency_seconds: float
    instance_id: str


def _request_json(url: str) -> dict[str, object]:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def _load_record(base_url: str, data_path: Path) -> dict[str, float | int | None]:
    info = _request_json(f"{base_url.rstrip('/')}/model-info")
    features = info.get("expected_features")
    if not isinstance(features, list) or not features:
        raise RuntimeError("/model-info did not return expected_features")
    frame = pd.read_parquet(data_path, columns=features)
    if frame.empty:
        raise RuntimeError(f"no rows found in {data_path}")
    row = frame.iloc[0]
    record: dict[str, float | int | None] = {}
    for feature in features:
        value = row[feature]
        record[feature] = (
            None
            if pd.isna(value)
            else value.item() if hasattr(value, "item") else value
        )
    return record


def _send_prediction(url: str, body: bytes, timeout: float) -> RequestResult:
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Connection": "close"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return RequestResult(
                status=response.status,
                latency_seconds=time.perf_counter() - started,
                instance_id=response.headers.get("X-Instance-ID", "unknown"),
            )
    except urllib.error.HTTPError as exc:
        exc.read()
        return RequestResult(
            status=exc.code,
            latency_seconds=time.perf_counter() - started,
            instance_id=exc.headers.get("X-Instance-ID", "unknown"),
        )
    except (OSError, TimeoutError):
        return RequestResult(
            status=0,
            latency_seconds=time.perf_counter() - started,
            instance_id="unavailable",
        )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[position]


def run_load_test(
    base_url: str,
    record: dict[str, float | int | None],
    total_requests: int,
    concurrency: int,
    timeout: float,
) -> dict[str, object]:
    endpoint = f"{base_url.rstrip('/')}/predict"
    body = json.dumps(record).encode("utf-8")
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(
            executor.map(
                lambda _: _send_prediction(endpoint, body, timeout),
                range(total_requests),
            )
        )
    elapsed = time.perf_counter() - started
    latencies = [result.latency_seconds for result in results]
    successes = [result for result in results if 200 <= result.status < 300]
    distribution = Counter(result.instance_id for result in successes)
    return {
        "total_requests": total_requests,
        "success_count": len(successes),
        "error_count": total_requests - len(successes),
        "throughput_requests_per_second": total_requests / elapsed,
        "average_latency_ms": 1000 * sum(latencies) / len(latencies),
        "p95_latency_ms": 1000 * _percentile(latencies, 0.95),
        "p99_latency_ms": 1000 * _percentile(latencies, 0.99),
        "instance_distribution": dict(sorted(distribution.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--data", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    if args.requests <= 0 or args.concurrency <= 0 or args.timeout <= 0:
        parser.error("requests, concurrency, and timeout must be positive")

    record = _load_record(args.url, args.data)
    summary = run_load_test(
        args.url, record, args.requests, args.concurrency, args.timeout
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
