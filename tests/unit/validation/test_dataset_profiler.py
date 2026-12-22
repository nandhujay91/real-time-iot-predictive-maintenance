"""Unit tests for the dataset profiler."""

import json

import pandas as pd
import pytest

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.validation.dataset_profiler import DatasetProfiler


def test_profile_generates_correct_statistics(tmp_path):
    """Test profiling of a small valid sensor dataset."""

    dataset = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, 25.0, 30.0],
            "pressure": [2.0, 3.0, 4.0],
        }
    )

    file_path = tmp_path / "sensor_data.csv"
    dataset.to_csv(file_path, index=False)

    profiler = DatasetProfiler(
        file_path=file_path,
        chunksize=2,
    )

    report = profiler.profile()

    assert report["total_rows"] == 3
    assert report["total_columns"] == 3

    assert report["missing_values"]["temperature"] == 0
    assert report["missing_values"]["pressure"] == 0

    temperature_stats = report["numeric_statistics"]["temperature"]

    assert temperature_stats["count"] == 3
    assert temperature_stats["min"] == 20.0
    assert temperature_stats["max"] == 30.0
    assert temperature_stats["mean"] == 25.0

    pressure_stats = report["numeric_statistics"]["pressure"]

    assert pressure_stats["count"] == 3
    assert pressure_stats["min"] == 2.0
    assert pressure_stats["max"] == 4.0
    assert pressure_stats["mean"] == 3.0

    assert report["timestamp"]["invalid_count"] == 0
    assert report["timestamp"]["out_of_order_transitions"] == 0


def test_profile_detects_invalid_timestamps(tmp_path):
    """Test detection of invalid timestamp values."""

    dataset = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "invalid_timestamp",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, 25.0, 30.0],
        }
    )

    file_path = tmp_path / "invalid_timestamps.csv"
    dataset.to_csv(file_path, index=False)

    profiler = DatasetProfiler(file_path=file_path)

    report = profiler.profile()

    assert report["timestamp"]["invalid_count"] == 1


def test_profile_detects_out_of_order_timestamps(tmp_path):
    """Test detection of timestamps out of chronological order."""

    dataset = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:20",
                "2026-01-01 10:00:10",
            ],
            "temperature": [20.0, 30.0, 25.0],
        }
    )

    file_path = tmp_path / "out_of_order.csv"
    dataset.to_csv(file_path, index=False)

    profiler = DatasetProfiler(
        file_path=file_path,
        chunksize=2,
    )

    report = profiler.profile()

    assert report["timestamp"]["out_of_order_transitions"] == 1


def test_profile_detects_missing_values(tmp_path):
    """Test detection of missing numeric values."""

    dataset = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "temperature": [20.0, None, 30.0],
        }
    )

    file_path = tmp_path / "missing_values.csv"
    dataset.to_csv(file_path, index=False)

    profiler = DatasetProfiler(file_path=file_path)

    report = profiler.profile()

    assert report["missing_values"]["temperature"] == 1
    assert report["numeric_statistics"]["temperature"]["count"] == 2


def test_profile_rejects_missing_timestamp_column(tmp_path):
    """Test rejection of datasets without the timestamp column."""

    dataset = pd.DataFrame(
        {
            "temperature": [20.0, 25.0],
            "pressure": [2.0, 3.0],
        }
    )

    file_path = tmp_path / "missing_timestamp.csv"
    dataset.to_csv(file_path, index=False)

    profiler = DatasetProfiler(file_path=file_path)

    with pytest.raises(DataValidationError):
        profiler.profile()


def test_profile_rejects_missing_file(tmp_path):
    """Test rejection of a dataset file that does not exist."""

    file_path = tmp_path / "missing.csv"

    with pytest.raises(DataValidationError):
        DatasetProfiler(file_path=file_path)


def test_profile_rejects_invalid_chunksize(tmp_path):
    """Test rejection of a zero or negative chunk size."""

    file_path = tmp_path / "sensor_data.csv"

    pd.DataFrame({"timestamp": ["2026-01-01 10:00:00"]}).to_csv(file_path, index=False)

    with pytest.raises(ValueError):
        DatasetProfiler(
            file_path=file_path,
            chunksize=0,
        )


def test_profile_rejects_non_csv_file(tmp_path):
    """Test rejection of unsupported file formats."""

    file_path = tmp_path / "sensor_data.txt"
    file_path.write_text("sensor data", encoding="utf-8")

    with pytest.raises(DataValidationError):
        DatasetProfiler(file_path=file_path)


def test_save_report_creates_json_file(tmp_path):
    """Test saving a profiling report as JSON."""

    output_path = tmp_path / "reports" / "profile.json"

    report = {
        "total_rows": 3,
        "total_columns": 2,
        "timestamp": {
            "invalid_count": 0,
        },
    }

    DatasetProfiler.save_report(
        report=report,
        output_path=output_path,
    )

    assert output_path.exists()

    with output_path.open("r", encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["total_rows"] == 3
    assert saved_report["total_columns"] == 2
