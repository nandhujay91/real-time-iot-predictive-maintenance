"""Unit tests for recording segment analysis."""

import json
from pathlib import Path

import pandas as pd
import pytest

from analysis.recording_segments import generate_recording_segments


def create_timestamp_csv(
    tmp_path: Path,
    timestamps: list[str],
) -> Path:
    """Create a temporary CSV containing timestamps."""
    input_path = tmp_path / "sensor_data.csv"

    pd.DataFrame({"timestamp": timestamps}).to_csv(
        input_path,
        index=False,
    )

    return input_path


def test_generates_single_segment(tmp_path: Path) -> None:
    """Continuous timestamps should produce one segment."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
            "2020-01-01 00:00:20",
        ],
    )

    output_path = tmp_path / "report.json"

    report = generate_recording_segments(
        input_path,
        output_path,
    )

    assert report["total_segments"] == 1
    assert report["total_gaps"] == 0
    assert report["valid_timestamps"] == 3
    assert report["segments"][0]["rows"] == 3
    assert output_path.exists()


def test_detects_multiple_segments(tmp_path: Path) -> None:
    """A large timestamp gap should start a new segment."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
            "2020-01-01 00:01:00",
            "2020-01-01 00:01:10",
        ],
    )

    report = generate_recording_segments(
        input_path,
        tmp_path / "report.json",
    )

    assert report["total_segments"] == 2
    assert report["total_gaps"] == 1
    assert report["segments"][0]["rows"] == 2
    assert report["segments"][1]["rows"] == 2


def test_detects_gap_across_chunk_boundary(
    tmp_path: Path,
) -> None:
    """A gap between chunks must not be missed."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
            "2020-01-01 00:01:00",
            "2020-01-01 00:01:10",
        ],
    )

    report = generate_recording_segments(
        input_path,
        tmp_path / "report.json",
        chunksize=2,
    )

    assert report["total_segments"] == 2
    assert report["total_gaps"] == 1


def test_ignores_invalid_timestamps(tmp_path: Path) -> None:
    """Invalid timestamps should be counted and excluded."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "2020-01-01 00:00:00",
            "invalid_timestamp",
            "2020-01-01 00:00:10",
        ],
    )

    report = generate_recording_segments(
        input_path,
        tmp_path / "report.json",
    )

    assert report["total_rows"] == 3
    assert report["valid_timestamps"] == 2
    assert report["invalid_timestamps"] == 1
    assert report["total_segments"] == 1


def test_writes_valid_json_report(tmp_path: Path) -> None:
    """The generated report should be valid JSON."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
        ],
    )

    output_path = tmp_path / "report.json"

    generate_recording_segments(input_path, output_path)

    with output_path.open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["total_segments"] == 1
    assert report["valid_timestamps"] == 2


def test_rejects_missing_input_file(tmp_path: Path) -> None:
    """A missing dataset should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        generate_recording_segments(
            tmp_path / "missing.csv",
            tmp_path / "report.json",
        )


@pytest.mark.parametrize(
    "chunksize",
    [0, -1],
)
def test_rejects_invalid_chunksize(
    tmp_path: Path,
    chunksize: int,
) -> None:
    """Chunksize must be positive."""
    input_path = create_timestamp_csv(
        tmp_path,
        ["2020-01-01 00:00:00"],
    )

    with pytest.raises(ValueError, match="chunksize"):
        generate_recording_segments(
            input_path,
            tmp_path / "report.json",
            chunksize=chunksize,
        )


def test_rejects_non_increasing_timestamps(
    tmp_path: Path,
) -> None:
    """Duplicate or out-of-order timestamps must be rejected."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "2020-01-01 00:00:10",
            "2020-01-01 00:00:10",
        ],
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        generate_recording_segments(
            input_path,
            tmp_path / "report.json",
        )


def test_rejects_empty_valid_timestamp_dataset(
    tmp_path: Path,
) -> None:
    """A dataset without valid timestamps must be rejected."""
    input_path = create_timestamp_csv(
        tmp_path,
        [
            "invalid",
            "not_a_timestamp",
        ],
    )

    with pytest.raises(ValueError, match="No valid timestamps"):
        generate_recording_segments(
            input_path,
            tmp_path / "report.json",
        )
