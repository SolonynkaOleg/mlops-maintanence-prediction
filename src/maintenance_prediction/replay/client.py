"""Narrow HTTP client for the load-balanced prediction API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, Sequence

from maintenance_prediction.replay.source import TelemetryEvent


class PredictionClientError(RuntimeError):
    """Raised for safe prediction API failures."""


@dataclass(frozen=True)
class ModelContract:
    dataset_version: str
    horizon: int
    features: tuple[str, ...]


@dataclass(frozen=True)
class PredictionResult:
    probability: float
    decision: int
    horizon: int
    mlflow_model_version: str
    mlflow_run_id: str


class PredictionClient(Protocol):
    def model_contract(self) -> ModelContract: ...

    def predict(self, events: Sequence[TelemetryEvent]) -> list[PredictionResult]: ...


class HttpPredictionClient:
    def __init__(self, base_url: str, timeout_seconds: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._contract: ModelContract | None = None

    def _json_request(self, path: str, payload: object | None = None) -> object:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise PredictionClientError("prediction API request failed") from exc

    def model_contract(self) -> ModelContract:
        if self._contract is None:
            value = self._json_request("/model-info")
            if not isinstance(value, dict):
                raise PredictionClientError("invalid model-info response")
            try:
                self._contract = ModelContract(
                    dataset_version=str(value["dataset_version"]),
                    horizon=int(value["prediction_horizon"]),
                    features=tuple(str(item) for item in value["expected_features"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise PredictionClientError("invalid model-info response") from exc
        return self._contract

    def predict(self, events: Sequence[TelemetryEvent]) -> list[PredictionResult]:
        contract = self.model_contract()
        payload = [
            {feature: event.features[feature] for feature in contract.features}
            for event in events
        ]
        value = self._json_request("/predict", payload)
        try:
            items = value["predictions"]
            results = [
                PredictionResult(
                    probability=float(item["failure_probability"]),
                    decision=int(item["prediction"]),
                    horizon=int(item["prediction_horizon"]),
                    mlflow_model_version=str(item["mlflow_model_version"]),
                    mlflow_run_id=str(item["mlflow_run_id"]),
                )
                for item in items
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise PredictionClientError("invalid prediction response") from exc
        if len(results) != len(events):
            raise PredictionClientError("prediction response size mismatch")
        if any(result.horizon != contract.horizon for result in results):
            raise PredictionClientError("prediction horizon changed during replay")
        return results
