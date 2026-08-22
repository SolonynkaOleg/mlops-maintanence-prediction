"""Registry-neutral model promotion policy shared by local and cloud targets."""

from __future__ import annotations

import os
import math
from dataclasses import dataclass

import numpy as np


class ModelGovernanceError(RuntimeError):
    """Raised when a registry action is unsafe or lacks required evidence."""


class PromotionRejectedError(ModelGovernanceError):
    """Raised when explicit promotion is attempted with failed gates."""


def _non_negative_float(environment_name: str, default: float) -> float:
    raw = os.getenv(environment_name, str(default))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ModelGovernanceError(
            f"{environment_name} must be a non-negative number"
        ) from exc
    if not np.isfinite(value) or value < 0:
        raise ModelGovernanceError(
            f"{environment_name} must be a non-negative number"
        )
    return value


@dataclass(frozen=True)
class PromotionRules:
    """Auditable gates controlling whether a challenger may be promoted."""

    minimum_pr_auc_improvement: float = 0.01
    maximum_recall_drop: float = 0.02

    @classmethod
    def from_env(cls) -> "PromotionRules":
        return cls(
            minimum_pr_auc_improvement=_non_negative_float(
                "PROMOTION_MIN_PR_AUC_IMPROVEMENT", 0.01
            ),
            maximum_recall_drop=_non_negative_float(
                "PROMOTION_MAX_RECALL_DROP", 0.02
            ),
        )

    def evaluate(
        self,
        *,
        champion_pr_auc: float | None,
        challenger_pr_auc: float | None,
        champion_recall: float | None,
        challenger_recall: float | None,
        artifact_loaded: bool,
        inference_smoke_passed: bool,
    ) -> dict[str, dict[str, object]]:
        pr_delta = (
            challenger_pr_auc - champion_pr_auc
            if champion_pr_auc is not None and challenger_pr_auc is not None
            else None
        )
        recall_delta = (
            challenger_recall - champion_recall
            if champion_recall is not None and challenger_recall is not None
            else None
        )
        return {
            "minimum_pr_auc_improvement": {
                "passed": bool(
                    pr_delta is not None
                    and (
                        pr_delta >= self.minimum_pr_auc_improvement
                        or math.isclose(
                            pr_delta,
                            self.minimum_pr_auc_improvement,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                    )
                ),
                "actual": pr_delta,
                "required": self.minimum_pr_auc_improvement,
            },
            "recall_tolerance": {
                "passed": bool(
                    recall_delta is not None
                    and (
                        recall_delta >= -self.maximum_recall_drop
                        or math.isclose(
                            recall_delta,
                            -self.maximum_recall_drop,
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                    )
                ),
                "actual": recall_delta,
                "minimum_allowed": -self.maximum_recall_drop,
            },
            "artifact_loading": {"passed": artifact_loaded},
            "inference_smoke_test": {"passed": inference_smoke_passed},
        }
