"""Replay state machine, delayed-label maturation, and online evaluation."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Protocol

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from maintenance_prediction.replay.client import PredictionClient
from maintenance_prediction.replay.repository import ReplayRepository, StoredPrediction
from maintenance_prediction.replay.source import ReplayDataset


class Clock(Protocol):
    def now(self) -> datetime: ...


class RealClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class ReplayEngine:
    def __init__(
        self,
        dataset: ReplayDataset,
        client: PredictionClient,
        repository: ReplayRepository,
        clock: Clock | None = None,
        default_speed: float = 10.0,
        default_batch_size: int = 32,
    ) -> None:
        self.dataset = dataset
        self.client = client
        self.repository = repository
        self.clock = clock or RealClock()
        self.repository.create_schema()
        self.repository.initialize(
            dataset.dataset_version,
            len(dataset.events),
            default_speed,
            default_batch_size,
        )

    def start(self, speed: float | None = None, batch_size: int | None = None):
        state = self.repository.get_state()
        selected_speed = state.speed if speed is None else speed
        selected_batch = state.batch_size if batch_size is None else batch_size
        if selected_speed <= 0 or selected_batch <= 0:
            raise ValueError("replay speed and batch size must be positive")
        return self.repository.set_control("running", selected_speed, selected_batch)

    def pause(self):
        state = self.repository.get_state()
        if state.status == "running":
            return self.repository.set_control("paused")
        return state

    def resume(self):
        state = self.repository.get_state()
        if state.status == "paused":
            return self.repository.set_control("running")
        return state

    def reset(self):
        return self.repository.reset()

    def step(self) -> int:
        state = self.repository.get_state()
        if state.status != "running":
            return 0
        if state.cursor >= len(self.dataset.events):
            self.repository.set_control("completed")
            return 0

        first_cycle = self.dataset.events[state.cursor].cycle
        end = state.cursor
        while (
            end < len(self.dataset.events)
            and end - state.cursor < state.batch_size
            and self.dataset.events[end].cycle == first_cycle
        ):
            end += 1
        events = self.dataset.events[state.cursor:end]
        results = self.client.predict(events)
        logical_time = self.clock.now()
        stored = [
            StoredPrediction(
                dataset_version=self.dataset.dataset_version,
                asset_id=event.asset_id,
                cycle=event.cycle,
                logical_prediction_time=logical_time,
                failure_probability=result.probability,
                decision=result.decision,
                prediction_horizon=result.horizon,
                mlflow_model_version=result.mlflow_model_version,
                mlflow_run_id=result.mlflow_run_id,
            )
            for event, result in zip(events, results, strict=True)
        ]
        self.repository.persist_batch(stored, end, first_cycle)
        self._mature(first_cycle, logical_time)
        if end >= len(self.dataset.events):
            self.repository.set_control("completed")
        return len(events)

    def _mature(self, logical_cycle: int, logical_time: datetime) -> int:
        labels: list[tuple[str, int, int]] = []
        for key in self.repository.pending_keys():
            truth = self.dataset.ground_truth[key]
            if truth.mature_cycle <= logical_cycle:
                labels.append((key[0], key[1], truth.label))
        return self.repository.mature(labels, logical_time) if labels else 0

    def status(self) -> dict[str, object]:
        state = self.repository.get_state()
        return {
            "dataset_version": state.dataset_version,
            "status": state.status,
            "cursor": state.cursor,
            "total_events": state.total_events,
            "progress": state.cursor / state.total_events if state.total_events else 1.0,
            "logical_cycle": state.logical_cycle,
            "speed": state.speed,
            "batch_size": state.batch_size,
            "labels": self.repository.label_counts(),
        }

    def metrics(self) -> dict[str, object]:
        values = self.repository.matured_values()
        if not values:
            return {"matured_count": 0, "metrics_available": False}
        labels = np.asarray([item[0] for item in values], dtype=int)
        decisions = np.asarray([item[1] for item in values], dtype=int)
        probabilities = np.asarray([item[2] for item in values], dtype=float)
        matrix = confusion_matrix(labels, decisions, labels=[0, 1]).astype(int)
        return {
            "matured_count": len(values),
            "metrics_available": True,
            "pr_auc": float(average_precision_score(labels, probabilities)),
            "roc_auc": (
                float(roc_auc_score(labels, probabilities))
                if len(np.unique(labels)) > 1
                else None
            ),
            "precision": float(precision_score(labels, decisions, zero_division=0)),
            "recall": float(recall_score(labels, decisions, zero_division=0)),
            "f1": float(f1_score(labels, decisions, zero_division=0)),
            "confusion_matrix": matrix.tolist(),
            "class_distribution": {
                "0": int((labels == 0).sum()),
                "1": int((labels == 1).sum()),
            },
        }


class ReplayWorker:
    def __init__(self, engine: ReplayEngine) -> None:
        self.engine = engine
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="replay-worker")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=20)

    def _run(self) -> None:
        while not self._stop.is_set():
            state = self.engine.repository.get_state()
            if state.status == "running":
                processed = self.engine.step()
                if processed:
                    self._stop.wait(1.0 / state.speed)
                    continue
            self._stop.wait(0.1)
