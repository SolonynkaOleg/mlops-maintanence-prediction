"""Acquire and prepare the NASA C-MAPSS FD001 dataset."""

from __future__ import annotations

import os
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pandas as pd

CMAPSS_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
REQUIRED_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
TELEMETRY_COLUMNS = (
    "unit_id",
    "cycle",
    "operational_setting_1",
    "operational_setting_2",
    "operational_setting_3",
    *(f"sensor_{number:02d}" for number in range(1, 22)),
)
OUTPUT_COLUMNS = (*TELEMETRY_COLUMNS, "source_split", "asset_id", "rul", "target")

Downloader = Callable[[str, Path], None]


class CmapssDataError(ValueError):
    """Raised when the FD001 source data is incomplete or invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def _safe_archive_name(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise CmapssDataError(f"unsafe path in NASA ZIP: {name!r}")
    if path.parts and ":" in path.parts[0]:
        raise CmapssDataError(f"unsafe path in NASA ZIP: {name!r}")
    return path


def _stage_required_files(archive_path: Path, staging_dir: Path) -> None:
    if not zipfile.is_zipfile(archive_path):
        raise CmapssDataError("downloaded NASA archive is not a readable ZIP file")

    try:
        with zipfile.ZipFile(archive_path) as archive:
            matches: dict[str, list[zipfile.ZipInfo]] = {
                name: [] for name in REQUIRED_FILES
            }
            for member in archive.infolist():
                safe_name = _safe_archive_name(member.filename)
                if not member.is_dir() and safe_name.name in matches:
                    matches[safe_name.name].append(member)

            missing = [name for name, entries in matches.items() if not entries]
            duplicates = [name for name, entries in matches.items() if len(entries) > 1]
            if missing:
                raise CmapssDataError(
                    "NASA ZIP is missing required file(s): " + ", ".join(missing)
                )
            if duplicates:
                raise CmapssDataError(
                    "NASA ZIP has duplicate required file(s): " + ", ".join(duplicates)
                )

            for name, entries in matches.items():
                destination = staging_dir / name
                with archive.open(entries[0]) as source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output)
                if destination.stat().st_size == 0:
                    raise CmapssDataError(f"NASA ZIP contains an empty required file: {name}")
    except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
        raise CmapssDataError(f"could not read downloaded NASA ZIP: {exc}") from exc


def ensure_raw_data(raw_dir: Path, downloader: Downloader = _download) -> bool:
    """Ensure all FD001 raw files exist, returning True when a download occurred."""
    raw_dir = Path(raw_dir)
    if all((raw_dir / name).is_file() for name in REQUIRED_FILES):
        return False

    with tempfile.TemporaryDirectory(prefix="cmapss-download-") as temporary:
        temporary_dir = Path(temporary)
        archive_path = temporary_dir / "CMAPSSData.zip"
        staging_dir = temporary_dir / "staged"
        staging_dir.mkdir()
        try:
            downloader(CMAPSS_URL, archive_path)
        except Exception as exc:
            raise CmapssDataError(f"failed to download NASA C-MAPSS archive: {exc}") from exc
        _stage_required_files(archive_path, staging_dir)

        raw_dir.mkdir(parents=True, exist_ok=True)
        pending: list[tuple[Path, Path]] = []
        try:
            for name in REQUIRED_FILES:
                source = staging_dir / name
                staged_destination = raw_dir / f".{name}.new"
                shutil.copyfile(source, staged_destination)
                if _sha256(source) != _sha256(staged_destination):
                    raise CmapssDataError(f"failed to stage raw file safely: {name}")
                pending.append((staged_destination, raw_dir / name))
            for staged_destination, destination in pending:
                os.replace(staged_destination, destination)
        finally:
            for staged_destination, _ in pending:
                staged_destination.unlink(missing_ok=True)

    missing_after = [name for name in REQUIRED_FILES if not (raw_dir / name).is_file()]
    if missing_after:
        raise CmapssDataError(
            "raw-data acquisition did not create required file(s): "
            + ", ".join(missing_after)
        )
    return True


def read_telemetry(path: Path, source_split: str) -> pd.DataFrame:
    """Read and strictly validate an FD001 train or test telemetry file."""
    try:
        frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise CmapssDataError(f"could not parse telemetry file {path}: {exc}") from exc

    if frame.shape[1] != len(TELEMETRY_COLUMNS):
        raise CmapssDataError(
            f"{path} must contain exactly 26 telemetry fields per row; "
            f"parsed {frame.shape[1]} columns"
        )
    frame.columns = TELEMETRY_COLUMNS
    if frame.empty:
        raise CmapssDataError(f"telemetry file is empty: {path}")
    if frame.isna().any().any():
        raise CmapssDataError(f"telemetry file contains missing values: {path}")

    try:
        frame = frame.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise CmapssDataError(f"telemetry file contains non-numeric values: {path}") from exc

    for column in ("unit_id", "cycle"):
        values = frame[column]
        if ((values % 1) != 0).any() or (values <= 0).any():
            raise CmapssDataError(f"{column} must contain positive integers in {path}")
        frame[column] = values.astype("int64")

    if frame.duplicated(["unit_id", "cycle"]).any():
        raise CmapssDataError(
            f"duplicate (unit_id, cycle) pairs found in {source_split} telemetry"
        )
    cycle_changes = frame.groupby("unit_id", sort=False)["cycle"].diff()
    if (cycle_changes.dropna() <= 0).any():
        raise CmapssDataError(
            f"cycles must be strictly increasing in original order for each {source_split} unit"
        )

    frame["source_split"] = source_split
    frame["asset_id"] = frame["unit_id"].map(
        lambda unit_id: f"{source_split}:{unit_id:03d}"
    )
    return frame


def read_test_rul(path: Path, test_unit_ids: list[int]) -> dict[int, int]:
    """Read terminal RUL values and map them to sorted test unit IDs."""
    try:
        frame = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise CmapssDataError(f"could not parse test RUL file {path}: {exc}") from exc
    if frame.shape[1] != 1 or len(frame) != len(test_unit_ids):
        raise CmapssDataError(
            "RUL_FD001.txt must contain exactly one value per test unit "
            f"({len(test_unit_ids)} expected, {len(frame)} rows and {frame.shape[1]} columns found)"
        )
    try:
        values = pd.to_numeric(frame.iloc[:, 0], errors="raise")
    except (ValueError, TypeError) as exc:
        raise CmapssDataError("RUL_FD001.txt must contain integers only") from exc
    if values.isna().any() or ((values % 1) != 0).any() or (values < 0).any():
        raise CmapssDataError(
            "RUL_FD001.txt must contain exactly one non-negative integer per test unit"
        )
    return dict(zip(sorted(test_unit_ids), values.astype("int64"), strict=True))


def add_labels(
    train: pd.DataFrame,
    test: pd.DataFrame,
    test_rul_by_unit: dict[int, int],
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate remaining useful life and the binary prediction target."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise CmapssDataError("prediction horizon must be a positive integer")

    train = train.copy()
    test = test.copy()
    train["rul"] = train.groupby("unit_id")["cycle"].transform("max") - train["cycle"]

    observed_max = test.groupby("unit_id")["cycle"].transform("max")
    terminal_offsets = test["unit_id"].map(test_rul_by_unit)
    if terminal_offsets.isna().any():
        raise CmapssDataError("a test unit has no corresponding RUL value")
    test["rul"] = observed_max + terminal_offsets.astype("int64") - test["cycle"]

    for frame in (train, test):
        frame["rul"] = frame["rul"].astype("int64")
        frame["target"] = (frame["rul"] <= horizon).astype("int8")
    return train, test


def _write_parquet(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        frame.to_parquet(temporary_path, index=False, engine="pyarrow")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_data(
    raw_dir: Path,
    processed_dir: Path,
    horizon: int = 30,
    downloader: Downloader = _download,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Acquire, validate, label, and write the FD001 train and test datasets."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise CmapssDataError("prediction horizon must be a positive integer")

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    downloaded = ensure_raw_data(raw_dir, downloader)
    train = read_telemetry(raw_dir / "train_FD001.txt", "train")
    test = read_telemetry(raw_dir / "test_FD001.txt", "test")
    test_units = sorted(test["unit_id"].unique().tolist())
    test_rul = read_test_rul(raw_dir / "RUL_FD001.txt", test_units)
    train, test = add_labels(train, test, test_rul, horizon)

    train = train.sort_values(["asset_id", "cycle"], kind="stable").loc[:, OUTPUT_COLUMNS]
    test = test.sort_values(["asset_id", "cycle"], kind="stable").loc[:, OUTPUT_COLUMNS]
    train_path = processed_dir / "train_fd001.parquet"
    test_path = processed_dir / "test_fd001.parquet"
    _write_parquet(train, train_path)
    _write_parquet(test, test_path)

    action = "downloaded" if downloaded else "reused"
    print(f"FD001 raw data: {action}")
    print(f"Train output: {train_path}")
    print(f"Test output: {test_path}")
    print(f"Train: {train['asset_id'].nunique()} assets, {len(train)} rows")
    print(f"Test: {test['asset_id'].nunique()} assets, {len(test)} rows")
    print(f"Train target distribution: {train['target'].value_counts().sort_index().to_dict()}")
    print(f"Test target distribution: {test['target'].value_counts().sort_index().to_dict()}")
    return train, test
