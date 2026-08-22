from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from maintenance_prediction.data.cmapss import TELEMETRY_COLUMNS, CmapssDataError
from maintenance_prediction.data.pipeline import (
    DEFAULT_SPLIT_RATIOS,
    PIPELINE_OUTPUT_COLUMNS,
    SPLIT_NAMES,
    add_rul_and_failure_label,
    prepare_dataset,
    split_by_asset,
    validate_dataset,
)


def dataset(asset_count: int = 10, cycles: int = 4) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for asset_number in range(1, asset_count + 1):
        for cycle in range(1, cycles + 1):
            row: dict[str, object] = {
                "unit_id": asset_number,
                "cycle": cycle,
                "operational_setting_1": 0.1,
                "operational_setting_2": 0.2,
                "operational_setting_3": 0.3,
                "source_split": "train",
                "asset_id": f"train:{asset_number:03d}",
            }
            row.update(
                {f"sensor_{number:02d}": float(number) for number in range(1, 22)}
            )
            rows.append(row)
    return pd.DataFrame(rows).loc[
        :, (*TELEMETRY_COLUMNS, "source_split", "asset_id")
    ]


def telemetry_row(unit_id: int, cycle: int) -> str:
    values = [f"{number / 10:.1f}" for number in range(1, 25)]
    return " ".join([str(unit_id), str(cycle), *values])


def populate_raw(raw_dir: Path) -> None:
    raw_dir.mkdir()
    for source_name in ("train", "test"):
        rows = [
            telemetry_row(unit_id, cycle)
            for unit_id in range(1, 6)
            for cycle in range(1, 5)
        ]
        (raw_dir / f"{source_name}_FD001.txt").write_text(
            "\n".join(rows), encoding="utf-8"
        )
    (raw_dir / "RUL_FD001.txt").write_text("0\n" * 5, encoding="utf-8")


def test_rul_is_maximum_asset_cycle_minus_current_cycle() -> None:
    labelled = add_rul_and_failure_label(dataset(asset_count=2, cycles=4), horizon=2)

    assert labelled.groupby("asset_id")["rul"].apply(list).tolist() == [
        [3, 2, 1, 0],
        [3, 2, 1, 0],
    ]


def test_failure_label_is_correct_below_at_and_above_horizon() -> None:
    labelled = add_rul_and_failure_label(dataset(asset_count=1, cycles=4), horizon=2)

    assert labelled["rul"].tolist() == [3, 2, 1, 0]
    assert labelled["failure_within_horizon"].tolist() == [0, 1, 1, 1]


def test_asset_split_is_deterministic_for_fixed_seed() -> None:
    frame = add_rul_and_failure_label(dataset(), horizon=2)

    first = split_by_asset(frame, DEFAULT_SPLIT_RATIOS, seed=73)
    second = split_by_asset(frame, DEFAULT_SPLIT_RATIOS, seed=73)

    for name in SPLIT_NAMES:
        assert first[name]["asset_id"].unique().tolist() == second[name][
            "asset_id"
        ].unique().tolist()


def test_assets_are_isolated_and_cycles_remain_chronological() -> None:
    frame = add_rul_and_failure_label(dataset(), horizon=2)
    splits = split_by_asset(frame, DEFAULT_SPLIT_RATIOS, seed=42)

    asset_sets = {name: set(split["asset_id"]) for name, split in splits.items()}
    assert set.union(*asset_sets.values()) == set(frame["asset_id"])
    for left_index, left_name in enumerate(SPLIT_NAMES):
        for right_name in SPLIT_NAMES[left_index + 1 :]:
            assert asset_sets[left_name].isdisjoint(asset_sets[right_name])
    for split in splits.values():
        assert split.groupby("asset_id")["cycle"].apply(list).map(
            lambda values: values == sorted(values)
        ).all()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns="sensor_01"), "missing required"),
        (lambda frame: frame.assign(sensor_01=None), "null values"),
        (lambda frame: pd.concat([frame, frame.iloc[[0]]]), "duplicate"),
        (lambda frame: frame.assign(cycle=0), "positive integers"),
        (
            lambda frame: pd.concat([frame.iloc[[1]], frame.iloc[[0]], frame.iloc[2:]]),
            "strictly increasing",
        ),
    ],
)
def test_invalid_input_fails(mutate, message: str) -> None:
    with pytest.raises(CmapssDataError, match=message):
        validate_dataset(mutate(dataset(asset_count=1)))


def test_invalid_split_ratios_fail() -> None:
    frame = add_rul_and_failure_label(dataset(), horizon=2)
    with pytest.raises(CmapssDataError, match="sum to 1.0"):
        split_by_asset(
            frame,
            {"train": 0.5, "validation": 0.2, "test": 0.2, "simulation": 0.2},
        )


def test_pipeline_writes_splits_and_complete_manifest(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    populate_raw(raw_dir)

    splits, manifest = prepare_dataset(
        raw_dir, processed_dir, horizon=2, seed=17
    )

    for name in SPLIT_NAMES:
        output_path = processed_dir / f"{name}.parquet"
        assert output_path.is_file()
        on_disk = pd.read_parquet(output_path)
        assert tuple(on_disk.columns) == PIPELINE_OUTPUT_COLUMNS
        pd.testing.assert_frame_equal(on_disk, splits[name])
    manifest_path = processed_dir / "manifest.json"
    on_disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert on_disk_manifest == manifest
    assert manifest["configuration"] == {
        "horizon": 2,
        "random_seed": 17,
        "split_ratios": DEFAULT_SPLIT_RATIOS,
    }
    assert len(manifest["source_checksum"]) == 64
    assert len(manifest["dataset_version"]) == 64
    assert set(manifest["source_file_checksums"]) == {
        "train_FD001.txt",
        "test_FD001.txt",
        "RUL_FD001.txt",
    }
    assert sum(manifest["row_counts"].values()) == 40
    for name in SPLIT_NAMES:
        assert sum(manifest["class_distribution"][name].values()) == manifest[
            "row_counts"
        ][name]
