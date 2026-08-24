from __future__ import annotations

import argparse
from pathlib import Path

from maintenance_prediction.kfp_pipeline import KFP_IMAGE
from maintenance_prediction.kfp_pipeline.pipeline import compile_pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("deploy/kfp/compiled/maintenance-prediction.yaml"),
    )
    parser.add_argument("--image", default=KFP_IMAGE)
    args = parser.parse_args()
    print(compile_pipeline(args.output, args.image))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
