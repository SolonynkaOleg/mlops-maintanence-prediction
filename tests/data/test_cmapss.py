from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from maintenance_prediction.cli import positive_integer
from maintenance_prediction.data.cmapss import (
    OUTPUT_COLUMNS,
    REQUIRED_FILES,
    TELEMETRY_COLUMNS,
    CmapssDataError,
    add_labels,
    ensure_raw_data,
    prepare_data,
    read_telemetry,
    read_test_rul,
)


def telemetry_row(unit_id: int = 1, cycle: int = 1) -> str:
    settings_and_sensors = [f"{number / 10:.1f}" for number in range(1, 25)]
    return " ".join([str(unit_id), str(cycle), *settings_and_sensors])


def write_zip(path: Path, entries: list[tuple[str, str]] | None = None) -> None:
    entries = entries or [
        ("CMAPSSData/train_FD001.txt", telemetry_row()),
        ("CMAPSSData/test_FD001.txt", telemetry_row()),
        ("CMAPSSData/RUL_FD001.txt", "5\n"),
    ]
    with zipfile.ZipFile(path, "w") as archive:
        for name, contents in entries:
            archive.writestr(name, contents)


def zip_downloader(zip_path: Path, calls: list[str] | None = None):
    def download(url: str, destination: Path) -> None:
        if calls is not None:
            calls.append(url)
        destination.write_bytes(zip_path.read_bytes())

    return download


def populate_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True)
    (raw_dir / "train_FD001.txt").write_text(
        "\n".join([telemetry_row(2, 2), telemetry_row(1, 1), telemetry_row(1, 2)]),
        encoding="utf-8",
    )
    (raw_dir / "test_FD001.txt").write_text(
        "\n".join([telemetry_row(2, 2), telemetry_row(1, 1), telemetry_row(1, 2)]),
        encoding="utf-8",
    )
    (raw_dir / "RUL_FD001.txt").write_text("2\n3\n", encoding="utf-8")


def test_existing_raw_files_prevent_download(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    populate_raw(raw_dir)

    def unexpected_download(_url: str, _destination: Path) -> None:
        pytest.fail("download should not be called")

    assert ensure_raw_data(raw_dir, unexpected_download) is False


def test_missing_raw_files_trigger_download(tmp_path: Path) -> None:
    archive = tmp_path / "source.zip"
    write_zip(archive)
    calls: list[str] = []

    assert ensure_raw_data(tmp_path / "raw", zip_downloader(archive, calls)) is True
    assert len(calls) == 1


def test_only_required_fd001_files_are_acquired(tmp_path: Path) -> None:
    archive = tmp_path / "source.zip"
    entries = [
        ("train_FD001.txt", telemetry_row()),
        ("nested/test_FD001.txt", telemetry_row()),
        ("nested/RUL_FD001.txt", "5\n"),
        ("nested/train_FD002.txt", "not needed"),
        ("README.txt", "not needed"),
    ]
    write_zip(archive, entries)
    raw_dir = tmp_path / "raw"

    ensure_raw_data(raw_dir, zip_downloader(archive))

    assert sorted(path.name for path in raw_dir.iterdir()) == sorted(REQUIRED_FILES)


@pytest.mark.parametrize("failure", ["missing", "duplicate"])
def test_missing_or_duplicate_zip_entries_fail(tmp_path: Path, failure: str) -> None:
    archive = tmp_path / "source.zip"
    entries = [
        ("train_FD001.txt", telemetry_row()),
        ("test_FD001.txt", telemetry_row()),
        ("RUL_FD001.txt", "5\n"),
    ]
    if failure == "missing":
        entries.pop()
    else:
        entries.append(("nested/train_FD001.txt", telemetry_row()))
    write_zip(archive, entries)

    with pytest.raises(CmapssDataError, match=failure):
        ensure_raw_data(tmp_path / "raw", zip_downloader(archive))


def test_corrupted_zip_fails(tmp_path: Path) -> None:
    def corrupt_download(_url: str, destination: Path) -> None:
        destination.write_bytes(b"not a zip")

    with pytest.raises(CmapssDataError, match="readable ZIP"):
        ensure_raw_data(tmp_path / "raw", corrupt_download)


def test_failed_acquisition_leaves_existing_raw_files_unchanged(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    existing = raw_dir / "train_FD001.txt"
    existing.write_text("keep me", encoding="utf-8")

    def failed_download(_url: str, _destination: Path) -> None:
        raise OSError("connection lost")

    with pytest.raises(CmapssDataError, match="failed to download"):
        ensure_raw_data(raw_dir, failed_download)
    assert existing.read_text(encoding="utf-8") == "keep me"
    assert sorted(path.name for path in raw_dir.iterdir()) == ["train_FD001.txt"]


def test_telemetry_has_expected_source_columns(tmp_path: Path) -> None:
    path = tmp_path / "train.txt"
    path.write_text(telemetry_row(), encoding="utf-8")

    frame = read_telemetry(path, "train")

    assert tuple(frame.columns[:26]) == TELEMETRY_COLUMNS
    assert frame.loc[0, "asset_id"] == "train:001"
    assert frame.loc[0, "source_split"] == "train"


@pytest.mark.parametrize(
    "bad_row, message",
    [
        (telemetry_row().replace("0.1", "nan", 1), "missing values"),
        (" ".join(telemetry_row().split()[:-1]), "exactly 26"),
        (telemetry_row() + " 99", "exactly 26"),
    ],
)
def test_missing_values_and_invalid_field_counts_fail(
    tmp_path: Path, bad_row: str, message: str
) -> None:
    path = tmp_path / "bad.txt"
    path.write_text(bad_row, encoding="utf-8")
    with pytest.raises(CmapssDataError, match=message):
        read_telemetry(path, "train")


def test_duplicate_unit_cycle_pairs_fail(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.txt"
    path.write_text(f"{telemetry_row()}\n{telemetry_row()}\n", encoding="utf-8")
    with pytest.raises(CmapssDataError, match="duplicate"):
        read_telemetry(path, "train")


def test_out_of_order_cycles_fail(tmp_path: Path) -> None:
    path = tmp_path / "unordered.txt"
    path.write_text(
        f"{telemetry_row(cycle=2)}\n{telemetry_row(cycle=1)}\n", encoding="utf-8"
    )
    with pytest.raises(CmapssDataError, match="strictly increasing"):
        read_telemetry(path, "train")


def test_training_rul_is_calculated_from_maximum_cycle(tmp_path: Path) -> None:
    train_path = tmp_path / "train.txt"
    test_path = tmp_path / "test.txt"
    train_path.write_text(
        "\n".join(telemetry_row(1, cycle) for cycle in (1, 2, 3)), encoding="utf-8"
    )
    test_path.write_text(telemetry_row(), encoding="utf-8")
    train = read_telemetry(train_path, "train")
    test = read_telemetry(test_path, "test")

    labelled, _ = add_labels(train, test, {1: 0}, horizon=1)

    assert labelled["rul"].tolist() == [2, 1, 0]


def test_test_rul_is_calculated_from_terminal_cycle(tmp_path: Path) -> None:
    train_path = tmp_path / "train.txt"
    test_path = tmp_path / "test.txt"
    rul_path = tmp_path / "rul.txt"
    train_path.write_text(telemetry_row(), encoding="utf-8")
    test_path.write_text(
        "\n".join([telemetry_row(2, 1), telemetry_row(1, 1), telemetry_row(1, 2)]),
        encoding="utf-8",
    )
    rul_path.write_text("3\n7\n", encoding="utf-8")
    train = read_telemetry(train_path, "train")
    test = read_telemetry(test_path, "test")
    offsets = read_test_rul(rul_path, test["unit_id"].unique().tolist())

    _, labelled = add_labels(train, test, offsets, horizon=5)

    assert offsets == {1: 3, 2: 7}
    assert labelled["rul"].tolist() == [7, 4, 3]


def test_target_below_at_and_above_horizon(tmp_path: Path) -> None:
    train_path = tmp_path / "train.txt"
    test_path = tmp_path / "test.txt"
    train_path.write_text(
        "\n".join(telemetry_row(1, cycle) for cycle in range(1, 5)), encoding="utf-8"
    )
    test_path.write_text(telemetry_row(), encoding="utf-8")
    train = read_telemetry(train_path, "train")
    test = read_telemetry(test_path, "test")

    labelled, _ = add_labels(train, test, {1: 0}, horizon=2)

    assert labelled["rul"].tolist()[:3] == [3, 2, 1]
    assert labelled["target"].tolist()[:3] == [0, 1, 1]


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_invalid_horizons_fail(horizon: object) -> None:
    with pytest.raises(CmapssDataError, match="positive integer"):
        add_labels(pd.DataFrame(), pd.DataFrame(), {}, horizon)  # type: ignore[arg-type]
    with pytest.raises(Exception):
        positive_integer(str(horizon))


def test_parquet_outputs_have_expected_order_and_columns(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    populate_raw(raw_dir)

    train, test = prepare_data(raw_dir, processed_dir, horizon=2)

    train_disk = pd.read_parquet(processed_dir / "train_fd001.parquet")
    test_disk = pd.read_parquet(processed_dir / "test_fd001.parquet")
    assert tuple(train_disk.columns) == OUTPUT_COLUMNS
    assert tuple(test_disk.columns) == OUTPUT_COLUMNS
    assert train_disk[["asset_id", "cycle"]].values.tolist() == [
        ["train:001", 1],
        ["train:001", 2],
        ["train:002", 2],
    ]
    assert test_disk[["asset_id", "cycle"]].values.tolist() == [
        ["test:001", 1],
        ["test:001", 2],
        ["test:002", 2],
    ]
    pd.testing.assert_frame_equal(train.reset_index(drop=True), train_disk)
    pd.testing.assert_frame_equal(test.reset_index(drop=True), test_disk)
