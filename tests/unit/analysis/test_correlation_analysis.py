"""Unit tests for industrial sensor correlation analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from analysis.correlation_analysis import generate_correlation_report


@pytest.fixture
def sensor_dataset(tmp_path: Path) -> Path:
    """Create a sample industrial sensor dataset."""
    input_path = tmp_path / "sensor_data.csv"

    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2020-02-01 00:00:00",
                "2020-02-01 00:00:10",
                "2020-02-01 00:00:20",
                "2020-02-01 00:00:30",
                "2020-02-01 00:00:40",
            ],
            "TP2": [1, 2, 3, 4, 5],
            "TP3": [2, 4, 6, 8, 10],
            "Motor_current": [10, 8, 6, 4, 2],
            "Oil_temperature": [30, 30, 30, 30, 30],
        }
    )

    dataframe.to_csv(input_path, index=False)

    return input_path


def test_generates_correlation_report(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test successful correlation report generation."""
    output_path = tmp_path / "correlation_report.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
    )

    assert output_path.is_file()
    assert report["total_rows"] == 5
    assert report["sensor_count"] == 3
    assert report["sensor_columns_analyzed"] == [
        "TP2",
        "TP3",
        "Motor_current",
    ]


def test_calculates_perfect_positive_correlation(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test Pearson and Spearman positive correlations."""
    output_path = tmp_path / "positive_correlation.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
    )

    pearson = report["pearson_correlation_matrix"]["TP2"]["TP3"]
    spearman = report["spearman_correlation_matrix"]["TP2"]["TP3"]

    assert pearson == pytest.approx(1.0)
    assert spearman == pytest.approx(1.0)


def test_calculates_perfect_negative_correlation(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test perfect negative correlation between sensors."""
    output_path = tmp_path / "negative_correlation.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
    )

    correlation = report["pearson_correlation_matrix"]["TP2"]["Motor_current"]

    assert correlation == pytest.approx(-1.0)


def test_identifies_strong_correlations(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test identification of strong positive and negative correlations."""
    output_path = tmp_path / "strong_correlations.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
        strong_correlation_threshold=0.70,
    )

    strong_correlations = report["strong_correlations"]

    assert len(strong_correlations) == 3

    assert all(
        pair["absolute_pearson_correlation"] >= 0.70 for pair in strong_correlations
    )


def test_ranks_correlations_by_absolute_strength(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test correlation pairs are sorted by absolute Pearson value."""
    output_path = tmp_path / "ranked_correlations.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
    )

    ranked_pairs = report["ranked_correlation_pairs"]

    absolute_values = [pair["absolute_pearson_correlation"] for pair in ranked_pairs]

    assert absolute_values == sorted(
        absolute_values,
        reverse=True,
    )


def test_handles_invalid_numeric_values(
    tmp_path: Path,
) -> None:
    """Test invalid numeric values are converted to missing values."""
    input_path = tmp_path / "invalid_numeric.csv"
    output_path = tmp_path / "invalid_numeric_report.json"

    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2020-02-01 00:00:00",
                "2020-02-01 00:00:10",
                "2020-02-01 00:00:20",
                "2020-02-01 00:00:30",
            ],
            "TP2": [1, 2, "invalid", 4],
            "TP3": [2, 4, 6, 8],
        }
    )

    dataframe.to_csv(input_path, index=False)

    report = generate_correlation_report(
        input_path=input_path,
        output_path=output_path,
    )

    assert report["sensor_count"] == 2
    assert report["total_correlation_pairs"] == 1


def test_removes_constant_sensor_columns(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test constant-valued columns are excluded."""
    output_path = tmp_path / "constant_sensor_report.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
    )

    assert "Oil_temperature" not in report["sensor_columns_analyzed"]


def test_processes_dataset_in_multiple_chunks(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test correlation results remain consistent across chunk sizes."""
    output_path = tmp_path / "chunked_report.json"

    report = generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
        chunksize=2,
    )

    assert report["total_rows"] == 5
    assert report["sensor_count"] == 3


def test_writes_valid_json_report(
    sensor_dataset: Path,
    tmp_path: Path,
) -> None:
    """Test generated JSON report can be loaded."""
    output_path = tmp_path / "correlation_report.json"

    generate_correlation_report(
        input_path=sensor_dataset,
        output_path=output_path,
    )

    with output_path.open("r", encoding="utf-8") as file:
        loaded_report = json.load(file)

    assert loaded_report["sensor_count"] == 3
    assert "pearson_correlation_matrix" in loaded_report
    assert "spearman_correlation_matrix" in loaded_report


def test_rejects_missing_input_file(
    tmp_path: Path,
) -> None:
    """Test missing input file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        generate_correlation_report(
            input_path=tmp_path / "missing.csv",
            output_path=tmp_path / "report.json",
        )


@pytest.mark.parametrize("chunksize", [0, -1])
def test_rejects_invalid_chunksize(
    sensor_dataset: Path,
    tmp_path: Path,
    chunksize: int,
) -> None:
    """Test invalid chunksize values are rejected."""
    with pytest.raises(ValueError, match="chunksize"):
        generate_correlation_report(
            input_path=sensor_dataset,
            output_path=tmp_path / "report.json",
            chunksize=chunksize,
        )


@pytest.mark.parametrize(
    "threshold",
    [0, -0.5, 1.1],
)
def test_rejects_invalid_correlation_threshold(
    sensor_dataset: Path,
    tmp_path: Path,
    threshold: float,
) -> None:
    """Test invalid correlation thresholds are rejected."""
    with pytest.raises(ValueError, match="threshold"):
        generate_correlation_report(
            input_path=sensor_dataset,
            output_path=tmp_path / "report.json",
            strong_correlation_threshold=threshold,
        )


def test_rejects_empty_dataset(
    tmp_path: Path,
) -> None:
    """Test empty dataset is rejected."""
    input_path = tmp_path / "empty.csv"

    input_path.write_text(
        "timestamp,TP2,TP3\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="empty"):
        generate_correlation_report(
            input_path=input_path,
            output_path=tmp_path / "report.json",
        )


def test_rejects_dataset_with_insufficient_sensor_columns(
    tmp_path: Path,
) -> None:
    """Test dataset with only one variable sensor is rejected."""
    input_path = tmp_path / "single_sensor.csv"

    dataframe = pd.DataFrame(
        {
            "timestamp": [
                "2020-02-01 00:00:00",
                "2020-02-01 00:00:10",
                "2020-02-01 00:00:20",
            ],
            "TP2": [1, 2, 3],
        }
    )

    dataframe.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="At least two"):
        generate_correlation_report(
            input_path=input_path,
            output_path=tmp_path / "report.json",
        )


def test_rejects_identical_input_and_output_paths(
    sensor_dataset: Path,
) -> None:
    """Test input and output paths cannot be identical."""
    with pytest.raises(ValueError, match="different"):
        generate_correlation_report(
            input_path=sensor_dataset,
            output_path=sensor_dataset,
        )
