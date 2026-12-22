"""Unit tests for sensor descriptive analysis."""

import json

import pandas as pd
import pytest

from analysis.sensor_analysis import generate_sensor_summary


def test_generate_sensor_summary(tmp_path):
    """Test descriptive statistics on a small synthetic dataset."""

    input_file = tmp_path / "sensor_data.csv"
    output_file = tmp_path / "sensor_summary.json"

    dataframe = pd.DataFrame(
        {
            "TP2": [1.0, 2.0, 3.0, 4.0],
            "COMP": [0, 1, 1, 0],
            "timestamp": [
                "2020-01-01",
                "2020-01-02",
                "2020-01-03",
                "2020-01-04",
            ],
        }
    )

    dataframe.to_csv(input_file, index=False)

    report = generate_sensor_summary(
        input_path=input_file,
        output_path=output_file,
        chunksize=2,
    )

    assert report["total_rows"] == 4
    assert report["numeric_columns"] == 2

    assert report["statistics"]["TP2"]["count"] == 4
    assert report["statistics"]["TP2"]["minimum"] == 1.0
    assert report["statistics"]["TP2"]["maximum"] == 4.0
    assert report["statistics"]["TP2"]["mean"] == 2.5
    assert report["statistics"]["TP2"]["is_binary"] is False

    assert report["statistics"]["COMP"]["is_binary"] is True
    assert report["statistics"]["COMP"]["zero_count"] == 2
    assert report["statistics"]["COMP"]["one_count"] == 2

    assert output_file.exists()

    with output_file.open(encoding="utf-8") as file:
        saved_report = json.load(file)

    assert saved_report["total_rows"] == 4


def test_missing_input_file(tmp_path):
    """Test that a missing input file raises FileNotFoundError."""

    input_file = tmp_path / "missing.csv"
    output_file = tmp_path / "summary.json"

    with pytest.raises(FileNotFoundError):
        generate_sensor_summary(input_file, output_file)


def test_invalid_chunksize(tmp_path):
    """Test that zero chunksize is rejected."""

    input_file = tmp_path / "sensor_data.csv"
    output_file = tmp_path / "summary.json"

    pd.DataFrame({"TP2": [1.0, 2.0]}).to_csv(input_file, index=False)

    with pytest.raises(ValueError, match="chunksize"):
        generate_sensor_summary(
            input_file,
            output_file,
            chunksize=0,
        )


def test_dataset_without_numeric_columns(tmp_path):
    """Test that a dataset without numeric columns is rejected."""

    input_file = tmp_path / "text_data.csv"
    output_file = tmp_path / "summary.json"

    pd.DataFrame({"machine_status": ["running", "stopped"]}).to_csv(
        input_file, index=False
    )

    with pytest.raises(ValueError, match="No numeric columns"):
        generate_sensor_summary(input_file, output_file)
