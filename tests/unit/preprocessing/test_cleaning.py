"""Unit tests for industrial sensor data cleaning."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.preprocessing.cleaning import SensorDataCleaner


@pytest.fixture
def sensor_data() -> pd.DataFrame:
    """Create sample industrial sensor data."""

    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 10, 20, 30],
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
                "2026-01-01 10:00:30",
            ],
            "TP2": [1.2, 1.3, 1.4, 1.5],
            "TP3": [8.1, 8.2, 8.3, 8.4],
            "Oil_temperature": [60.0, 61.0, 62.0, 63.0],
        }
    )


def test_clean_generates_correct_report(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test cleaning of a valid dataset."""

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "processed" / "cleaned.csv"

    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(input_path, output_path)
    report = cleaner.clean()

    assert report["total_rows"] == 4
    assert report["cleaned_rows"] == 4
    assert report["removed_rows"] == 0
    assert report["invalid_timestamp_rows"] == 0

    assert output_path.is_file()

    cleaned_data = pd.read_csv(output_path)

    assert len(cleaned_data) == 4
    assert "Unnamed: 0" not in cleaned_data.columns
    assert "timestamp" in cleaned_data.columns


def test_clean_removes_invalid_timestamp_rows(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that rows with invalid timestamps are removed."""

    input_path = tmp_path / "invalid_timestamp.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.loc[1, "timestamp"] = "invalid_timestamp"
    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(input_path, output_path)
    report = cleaner.clean()

    assert report["total_rows"] == 4
    assert report["invalid_timestamp_rows"] == 1
    assert report["cleaned_rows"] == 3
    assert report["removed_rows"] == 1

    cleaned_data = pd.read_csv(output_path)

    assert len(cleaned_data) == 3
    assert cleaned_data["timestamp"].notna().all()


def test_clean_converts_invalid_numeric_values_to_nan(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that invalid numeric values are converted to NaN."""

    input_path = tmp_path / "invalid_numeric.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data["TP2"] = sensor_data["TP2"].astype(object)
    sensor_data.loc[1, "TP2"] = "invalid_value"

    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(input_path, output_path)
    report = cleaner.clean()

    assert report["invalid_numeric_values"]["TP2"] == 1
    assert report["cleaned_rows"] == 4
    assert report["removed_rows"] == 0

    cleaned_data = pd.read_csv(output_path)

    assert pd.isna(cleaned_data.loc[1, "TP2"])


def test_clean_replaces_infinite_values_with_nan(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that positive and negative infinity are replaced with NaN."""

    input_path = tmp_path / "infinite_values.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.loc[0, "TP2"] = np.inf
    sensor_data.loc[1, "TP2"] = -np.inf

    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(input_path, output_path)
    report = cleaner.clean()

    assert report["infinite_values_replaced"]["TP2"] == 2

    cleaned_data = pd.read_csv(output_path)

    assert cleaned_data["TP2"].isna().sum() == 2
    assert np.isfinite(cleaned_data["TP2"].dropna()).all()


def test_clean_processes_multiple_chunks(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test cleaning when the input is processed in multiple chunks."""

    input_path = tmp_path / "multiple_chunks.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(
        input_path=input_path,
        output_path=output_path,
        chunksize=2,
    )

    report = cleaner.clean()

    assert report["total_rows"] == 4
    assert report["cleaned_rows"] == 4
    assert report["removed_rows"] == 0

    cleaned_data = pd.read_csv(output_path)

    assert len(cleaned_data) == 4


def test_clean_removes_optional_index_column(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that the optional original index column is removed."""

    input_path = tmp_path / "with_index.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(input_path, output_path)
    cleaner.clean()

    cleaned_data = pd.read_csv(output_path)

    assert "Unnamed: 0" not in cleaned_data.columns


def test_clean_rejects_missing_timestamp_column(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that datasets without a timestamp column are rejected."""

    input_path = tmp_path / "missing_timestamp.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.drop(columns=["timestamp"]).to_csv(
        input_path,
        index=False,
    )

    cleaner = SensorDataCleaner(input_path, output_path)

    with pytest.raises(
        DataValidationError,
        match="Timestamp column not found: timestamp",
    ):
        cleaner.clean()


def test_clean_rejects_missing_input_file(
    tmp_path: Path,
) -> None:
    """Test that a nonexistent input file is rejected."""

    input_path = tmp_path / "missing.csv"
    output_path = tmp_path / "cleaned.csv"

    with pytest.raises(
        DataValidationError,
        match="Input dataset does not exist",
    ):
        SensorDataCleaner(input_path, output_path)


def test_clean_rejects_invalid_chunksize(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that zero and negative chunk sizes are rejected."""

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.to_csv(input_path, index=False)

    with pytest.raises(
        ValueError,
        match="chunksize must be greater than zero",
    ):
        SensorDataCleaner(input_path, output_path, chunksize=0)

    with pytest.raises(
        ValueError,
        match="chunksize must be greater than zero",
    ):
        SensorDataCleaner(input_path, output_path, chunksize=-1)


def test_clean_rejects_empty_dataset(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that a CSV containing headers but no rows is rejected."""

    input_path = tmp_path / "empty.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.iloc[0:0].to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(input_path, output_path)

    with pytest.raises(
        DataValidationError,
        match="Input dataset is empty",
    ):
        cleaner.clean()


def test_clean_handles_invalid_rows_across_chunks(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test correct row accounting when invalid timestamps span chunks."""

    input_path = tmp_path / "chunk_invalid.csv"
    output_path = tmp_path / "cleaned.csv"

    sensor_data.loc[0, "timestamp"] = "invalid_timestamp"
    sensor_data.loc[3, "timestamp"] = "invalid_timestamp"

    sensor_data.to_csv(input_path, index=False)

    cleaner = SensorDataCleaner(
        input_path=input_path,
        output_path=output_path,
        chunksize=2,
    )

    report = cleaner.clean()

    assert report["total_rows"] == 4
    assert report["invalid_timestamp_rows"] == 2
    assert report["cleaned_rows"] == 2
    assert report["removed_rows"] == 2

    cleaned_data = pd.read_csv(output_path)

    assert len(cleaned_data) == 2


def test_clean_rejects_same_input_and_output_path(
    tmp_path: Path,
    sensor_data: pd.DataFrame,
) -> None:
    """Test that the input dataset cannot be overwritten by the cleaner."""

    input_path = tmp_path / "input.csv"

    sensor_data.to_csv(input_path, index=False)

    with pytest.raises(
        ValueError,
        match="Input and output paths must be different",
    ):
        SensorDataCleaner(input_path, input_path)
