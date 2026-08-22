"""Train the existing challenger implementation in SageMaker script mode."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from maintenance_prediction.training.challenger import fit_challenger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    args = parser.parse_args()

    processed_dir = Path(os.getenv("SM_CHANNEL_PROCESSED", "/opt/ml/input/data/processed"))
    model_dir = Path(os.getenv("SM_MODEL_DIR", "/opt/ml/model"))
    _, metadata, _, _, _ = fit_challenger(
        processed_dir,
        model_dir,
        seed=args.seed,
        model_version=f"challenger-{args.dataset_version}",
        model_parameters={
            "n_estimators": args.n_estimators,
            "min_samples_leaf": args.min_samples_leaf,
        },
    )
    inference_code = model_dir / "code"
    inference_code.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).with_name("inference.py"), inference_code / "inference.py")
    requirements = Path(__file__).with_name("requirements.txt")
    if not requirements.exists():
        raise RuntimeError("script-mode source bundle is missing requirements.txt")
    shutil.copy2(requirements, inference_code / "requirements.txt")
    if metadata["dataset_version"] != args.dataset_version:
        raise RuntimeError("training manifest does not match DatasetVersion")
    metrics = metadata["evaluation_metrics"]
    assert isinstance(metrics, dict)
    validation = metrics["random_forest"]["validation"]["row_level"]
    print(f"validation:pr_auc={float(validation['pr_auc']):.12f}")


if __name__ == "__main__":
    main()
