import json

import pandas as pd
import pytest

from analysis.time_series_analysis import generate_time_series_report


def test_generate_time_series_report(tmp_path):
    input_path = tmp_path / "sensor.csv"
    output_path = tmp_path / "report.json"

    data = pd.DataFrame(
        {
            "timestamp": [
                "2025-01-01 10:00:00",
                "2025-01-01 10:00:10",
                "2025-01-01 10:00:20",
                "2025-01-01 10:00:55",
                "2025-01-01 10:01:05",
            ],
            "TP2": [1, 2, 3, 4, 5],
        }
    )
    data.to_csv(input_path, index=False)

    report = generate_time_series_report(
        input_path,
        output_path,
        chunksize=2,
    )

    assert report["total_rows"] == 5
    assert report["timestamp_quality"]["valid_timestamps"] == 5

    intervals = report["sampling_intervals"]

    assert intervals["interval_count"] == 4
    assert intervals["expected_interval_count"] == 3
    assert intervals["gap_count"] == 1
    assert intervals["maximum_interval_seconds"] == 35.0

    with output_path.open(encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["total_rows"] == 5


def test_invalid_timestamps_are_counted(tmp_path):
    input_path = tmp_path / "invalid.csv"
    output_path = tmp_path / "report.json"

    pd.DataFrame(
        {
            "timestamp": [
                "2025-01-01 10:00:00",
                "invalid",
                "2025-01-01 10:00:20",
            ]
        }
    ).to_csv(input_path, index=False)

    report = generate_time_series_report(input_path, output_path)

    assert report["timestamp_quality"]["invalid_timestamps"] == 1
    assert report["timestamp_quality"]["valid_timestamps"] == 2


def test_missing_timestamp_column(tmp_path):
    input_path = tmp_path / "missing.csv"
    output_path = tmp_path / "report.json"

    pd.DataFrame({"TP2": [1, 2, 3]}).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="timestamp"):
        generate_time_series_report(input_path, output_path)


def test_missing_input_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_time_series_report(
            tmp_path / "missing.csv",
            tmp_path / "report.json",
        )


def test_invalid_chunksize(tmp_path):
    input_path = tmp_path / "sensor.csv"
    pd.DataFrame({"timestamp": ["2025-01-01 10:00:00"]}).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="chunksize"):
        generate_time_series_report(input_path, tmp_path / "report.json", 0)


def test_empty_dataset(tmp_path):
    input_path = tmp_path / "empty.csv"
    output_path = tmp_path / "report.json"

    pd.DataFrame({"timestamp": []}).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="empty"):
        generate_time_series_report(input_path, output_path)
