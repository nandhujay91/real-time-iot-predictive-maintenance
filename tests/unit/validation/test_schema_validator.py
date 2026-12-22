"""Unit tests for industrial sensor dataset schema validation."""

from pathlib import Path

import pandas as pd
import pytest

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.validation.schema_validator import SchemaValidator


@pytest.fixture
def valid_sensor_data() -> pd.DataFrame:
    """Create a valid sensor dataset for testing."""

    return pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "TP2": [1.2, 1.3, 1.4],
            "TP3": [8.1, 8.2, 8.3],
            "H1": [7.1, 7.2, 7.3],
            "DV_pressure": [0.1, 0.2, 0.3],
            "Reservoirs": [8.0, 8.1, 8.2],
            "Oil_temperature": [60.0, 61.0, 62.0],
            "Motor_current": [2.0, 2.1, 2.2],
            "COMP": [1.0, 1.0, 0.0],
            "DV_eletric": [0.0, 0.0, 1.0],
            "Towers": [1.0, 1.0, 1.0],
            "MPG": [1.0, 1.0, 0.0],
            "LPS": [0.0, 0.0, 0.0],
            "Pressure_switch": [1.0, 1.0, 1.0],
            "Oil_level": [1.0, 1.0, 1.0],
            "Caudal_impulses": [1.0, 1.0, 1.0],
        }
    )


def test_validate_generates_correct_schema_report(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test schema validation with a valid dataset."""

    file_path = tmp_path / "valid_sensor_data.csv"
    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)
    report = validator.validate()

    assert report["total_rows"] == 3
    assert report["missing_columns"] == []
    assert report["unexpected_columns"] == []
    assert report["invalid_timestamps"] == 0
    assert report["schema_valid"] is True

    assert all(count == 0 for count in report["invalid_numeric_values"].values())


def test_validate_detects_missing_required_columns(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that missing required columns raise an exception."""

    file_path = tmp_path / "missing_columns.csv"

    invalid_data = valid_sensor_data.drop(columns=["TP2"])
    invalid_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)

    with pytest.raises(DataValidationError):
        validator.validate()


def test_validate_detects_unexpected_columns(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that unexpected columns are reported."""

    file_path = tmp_path / "unexpected_columns.csv"

    valid_sensor_data["unexpected_sensor"] = [10, 20, 30]
    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)
    report = validator.validate()

    assert report["unexpected_columns"] == ["unexpected_sensor"]


def test_validate_accepts_optional_columns(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that configured optional columns are accepted."""

    file_path = tmp_path / "optional_columns.csv"

    valid_sensor_data.insert(
        0,
        "Unnamed: 0",
        [0, 10, 20],
    )
    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)
    report = validator.validate()

    assert "Unnamed: 0" in report["columns_found"]
    assert report["unexpected_columns"] == []
    assert report["schema_valid"] is True


def test_validate_detects_invalid_timestamps(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test detection of timestamps that cannot be parsed."""

    file_path = tmp_path / "invalid_timestamps.csv"

    valid_sensor_data.loc[1, "timestamp"] = "invalid_timestamp"
    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)
    report = validator.validate()

    assert report["invalid_timestamps"] == 1
    assert report["schema_valid"] is False


def test_validate_detects_invalid_numeric_values(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test detection of invalid numeric sensor values."""

    file_path = tmp_path / "invalid_numeric.csv"

    valid_sensor_data["TP2"] = valid_sensor_data["TP2"].astype(object)
    valid_sensor_data.loc[1, "TP2"] = "invalid_value"

    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)
    report = validator.validate()

    assert report["invalid_numeric_values"]["TP2"] == 1
    assert report["schema_valid"] is False


def test_validate_accepts_numeric_values_stored_as_strings(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that numeric strings are accepted as valid numeric values."""

    file_path = tmp_path / "numeric_strings.csv"

    valid_sensor_data["TP2"] = ["1.2", "1.3", "1.4"]
    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)
    report = validator.validate()

    assert report["invalid_numeric_values"]["TP2"] == 0
    assert report["schema_valid"] is True


def test_validate_processes_multiple_chunks(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that all rows are processed across CSV chunks."""

    file_path = tmp_path / "multiple_chunks.csv"

    valid_sensor_data.to_csv(file_path, index=False)

    validator = SchemaValidator(
        file_path=file_path,
        chunksize=1,
    )

    report = validator.validate()

    assert report["total_rows"] == 3
    assert report["schema_valid"] is True


def test_validate_rejects_empty_dataset(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that an empty dataset is rejected."""

    file_path = tmp_path / "empty_dataset.csv"

    valid_sensor_data.iloc[0:0].to_csv(file_path, index=False)

    validator = SchemaValidator(file_path)

    with pytest.raises(DataValidationError, match="Dataset is empty"):
        validator.validate()


def test_validate_rejects_missing_file(
    tmp_path: Path,
) -> None:
    """Test that a nonexistent dataset file is rejected."""

    file_path = tmp_path / "missing_dataset.csv"

    with pytest.raises(DataValidationError, match="Dataset file does not exist"):
        SchemaValidator(file_path)


def test_validate_rejects_invalid_chunksize(
    tmp_path: Path,
    valid_sensor_data: pd.DataFrame,
) -> None:
    """Test that zero or negative chunk sizes are rejected."""

    file_path = tmp_path / "sensor_data.csv"
    valid_sensor_data.to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="chunksize must be greater than zero"):
        SchemaValidator(file_path, chunksize=0)

    with pytest.raises(ValueError, match="chunksize must be greater than zero"):
        SchemaValidator(file_path, chunksize=-1)
