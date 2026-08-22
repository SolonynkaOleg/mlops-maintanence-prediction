"""Add registry outcome to the versioned SageMaker pipeline summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation-dir", type=Path, default=Path("/opt/ml/processing/input/evaluation"))
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/ml/processing/summary"))
    parser.add_argument("--model-package-arn", required=True)
    parser.add_argument("--approval-status", choices=("Approved", "Rejected"), required=True)
    args = parser.parse_args()

    report = json.loads((args.evaluation_dir / "evaluation.json").read_text(encoding="utf-8"))
    report["registered_model_package_arn"] = args.model_package_arn
    report["model_approval_status"] = args.approval_status
    report["deployment_status"] = (
        "requested" if report.get("deployment_requested") and args.approval_status == "Approved"
        else "disabled_or_rejected"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pipeline-summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
