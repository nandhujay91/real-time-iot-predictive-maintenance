"""Unit tests for the data quality checker."""

import pandas as pd
import pytest

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.validation.data_quality import DataQualityChecker


def create_dataset(tmp_path, data, filename="sensor_data.csv"):
    """Create a temporary CSV dataset for testing."""

    file_path = tmp_path / filename

    pd.DataFrame(data).to_csv(
        file_path,
        index=False,
    )

    return file_path


def test_check_generates_correct_quality_report(tmp_path):
    """Test quality checks on a valid sensor dataset."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, 25.0, 30.0],
            "pressure": [2.0, 3.0, 4.0],
        },
    )

    checker = DataQualityChecker(
        file_path=file_path,
        expected_interval_seconds=10.0,
        gap_threshold_seconds=20.0,
    )

    report = checker.check()

    assert report["total_rows"] == 3
    assert report["invalid_timestamps"] == 0

    assert report["duplicate_timestamps_within_chunks_and_boundaries"] == 0

    assert report["missing_values"]["temperature"] == 0
    assert report["missing_values"]["pressure"] == 0

    assert report["sampling"]["interval_count"] == 2
    assert report["sampling"]["late_interval_count"] == 0
    assert report["sampling"]["gap_count"] == 0
    assert report["sampling"]["zero_intervals"] == 0
    assert report["sampling"]["negative_intervals"] == 0
    assert report["sampling"]["average_interval_seconds"] == 10.0


def test_check_detects_missing_values(tmp_path):
    """Test detection of missing sensor values."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, None, 30.0],
        },
    )

    checker = DataQualityChecker(file_path=file_path)

    report = checker.check()

    assert report["missing_values"]["temperature"] == 1
    assert report["missing_values"]["timestamp"] == 0


def test_check_detects_invalid_timestamps(tmp_path):
    """Test detection of invalid timestamp values."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "invalid_timestamp",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, 25.0, 30.0],
        },
    )

    checker = DataQualityChecker(file_path=file_path)

    report = checker.check()

    assert report["invalid_timestamps"] == 1


def test_check_detects_duplicate_timestamps_within_chunk(tmp_path):
    """Test detection of duplicate timestamps inside a chunk."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:10",
            ],
            "temperature": [20.0, 25.0, 26.0],
        },
    )

    checker = DataQualityChecker(
        file_path=file_path,
        chunksize=10,
    )

    report = checker.check()

    assert report["duplicate_timestamps_within_chunks_and_boundaries"] == 1
    assert report["sampling"]["zero_intervals"] == 1


def test_check_detects_duplicate_timestamps_across_chunks(tmp_path):
    """Test detection of duplicate timestamps at chunk boundaries."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, 25.0, 26.0, 30.0],
        },
    )

    checker = DataQualityChecker(
        file_path=file_path,
        chunksize=2,
    )

    report = checker.check()

    assert report["duplicate_timestamps_within_chunks_and_boundaries"] == 1


def test_check_detects_infinite_numeric_values(tmp_path):
    """Test detection of positive and negative infinity."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, float("inf"), float("-inf")],
        },
    )

    checker = DataQualityChecker(file_path=file_path)

    report = checker.check()

    assert report["infinite_numeric_values"]["temperature"] == 2


def test_check_detects_late_intervals_and_significant_gaps(tmp_path):
    """Test detection of late sampling intervals and significant gaps."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:35",
                "2026-01-01 10:01:10",
            ],
            "temperature": [20.0, 25.0, 30.0, 35.0],
        },
    )

    checker = DataQualityChecker(
        file_path=file_path,
        expected_interval_seconds=10.0,
        gap_threshold_seconds=20.0,
    )

    report = checker.check()

    sampling = report["sampling"]

    assert sampling["interval_count"] == 3
    assert sampling["late_interval_count"] == 2
    assert sampling["gap_count"] == 2
    assert sampling["average_interval_seconds"] == pytest.approx(23.3333333333)
    assert sampling["minimum_interval_seconds"] == 10.0
    assert sampling["maximum_interval_seconds"] == 35.0


def test_check_detects_zero_and_negative_intervals(tmp_path):
    """Test detection of zero and negative timestamp intervals."""

    file_path = create_dataset(
        tmp_path,
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:05",
            ],
            "temperature": [20.0, 25.0, 26.0, 22.0],
        },
    )

    checker = DataQualityChecker(
        file_path=file_path,
        chunksize=10,
    )

    report = checker.check()

    assert report["sampling"]["zero_intervals"] == 1
    assert report["sampling"]["negative_intervals"] == 1


def test_check_rejects_missing_timestamp_column(tmp_path):
    """Test rejection of datasets without the timestamp column."""

    file_path = create_dataset(
        tmp_path,
        {
            "temperature": [20.0, 25.0],
            "pressure": [2.0, 3.0],
        },
    )

    checker = DataQualityChecker(file_path=file_path)

    with pytest.raises(DataValidationError):
        checker.check()


def test_check_rejects_missing_file(tmp_path):
    """Test rejection of a dataset file that does not exist."""

    file_path = tmp_path / "missing.csv"

    with pytest.raises(DataValidationError):
        DataQualityChecker(file_path=file_path)


def test_check_rejects_invalid_chunksize(tmp_path):
    """Test rejection of an invalid chunk size."""

    file_path = create_dataset(
        tmp_path,
        {"timestamp": ["2026-01-01 10:00:00"]},
    )

    with pytest.raises(ValueError):
        DataQualityChecker(
            file_path=file_path,
            chunksize=0,
        )


def test_check_rejects_invalid_expected_interval(tmp_path):
    """Test rejection of a non-positive expected interval."""

    file_path = create_dataset(
        tmp_path,
        {"timestamp": ["2026-01-01 10:00:00"]},
    )

    with pytest.raises(ValueError):
        DataQualityChecker(
            file_path=file_path,
            expected_interval_seconds=0,
        )


def test_check_rejects_invalid_gap_threshold(tmp_path):
    """Test rejection of a gap threshold smaller than expected interval."""

    file_path = create_dataset(
        tmp_path,
        {"timestamp": ["2026-01-01 10:00:00"]},
    )

    with pytest.raises(ValueError):
        DataQualityChecker(
            file_path=file_path,
            expected_interval_seconds=10.0,
            gap_threshold_seconds=5.0,
        )


def test_check_rejects_empty_dataset(tmp_path):
    """Test rejection of a CSV containing headers but no data rows."""

    file_path = tmp_path / "empty.csv"

    pd.DataFrame(columns=["timestamp", "temperature"]).to_csv(file_path, index=False)

    checker = DataQualityChecker(file_path=file_path)

    with pytest.raises(DataValidationError, match="Dataset is empty"):
        checker.check()
