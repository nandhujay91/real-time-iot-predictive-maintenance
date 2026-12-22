"""Schema validation for industrial sensor datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.core.logging import get_logger

logger = get_logger(__name__)


class SchemaValidator:
    """Validate the structure and data types of sensor datasets."""

    REQUIRED_COLUMNS = {
        "timestamp",
        "TP2",
        "TP3",
        "H1",
        "DV_pressure",
        "Reservoirs",
        "Oil_temperature",
        "Motor_current",
        "COMP",
        "DV_eletric",
        "Towers",
        "MPG",
        "LPS",
        "Pressure_switch",
        "Oil_level",
        "Caudal_impulses",
    }

    OPTIONAL_COLUMNS = {
        "Unnamed: 0",
    }

    TIMESTAMP_COLUMNS = {
        "timestamp",
    }

    NUMERIC_COLUMNS = REQUIRED_COLUMNS - TIMESTAMP_COLUMNS

    def __init__(
        self,
        file_path: Path,
        chunksize: int = 100_000,
    ) -> None:
        self.file_path = Path(file_path)
        self.chunksize = chunksize

        if not self.file_path.is_file():
            raise DataValidationError(f"Dataset file does not exist: {self.file_path}")

        if self.chunksize <= 0:
            raise ValueError("chunksize must be greater than zero")

    def validate(self) -> dict[str, Any]:
        """Validate dataset columns, types and values."""

        logger.info(
            "Starting schema validation: %s",
            self.file_path,
        )

        try:
            header = pd.read_csv(
                self.file_path,
                nrows=0,
            ).columns.tolist()

            missing_columns = sorted(self.REQUIRED_COLUMNS - set(header))

            unexpected_columns = sorted(
                set(header) - self.REQUIRED_COLUMNS - self.OPTIONAL_COLUMNS
            )

            if missing_columns:
                raise DataValidationError(
                    f"Missing required columns: {missing_columns}"
                )

            total_rows = 0
            invalid_timestamps = 0
            invalid_numeric_values: dict[str, int] = {
                column: 0 for column in self.NUMERIC_COLUMNS
            }

            detected_dtypes: dict[str, str] = {}

            for chunk in pd.read_csv(
                self.file_path,
                chunksize=self.chunksize,
            ):
                total_rows += len(chunk)

                for column in chunk.columns:
                    detected_dtypes[column] = str(chunk[column].dtype)

                # Validate timestamp values.
                timestamps = pd.to_datetime(
                    chunk["timestamp"],
                    errors="coerce",
                )

                invalid_timestamps += int(timestamps.isna().sum())

                # Validate numeric sensor columns.
                for column in self.NUMERIC_COLUMNS:
                    numeric_values = pd.to_numeric(
                        chunk[column],
                        errors="coerce",
                    )

                    invalid_count = (
                        numeric_values.isna() & chunk[column].notna()
                    ).sum()

                    invalid_numeric_values[column] += int(invalid_count)

        except (
            OSError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            logger.exception("Schema validation failed")

            raise DataValidationError(
                f"Unable to validate dataset schema: {self.file_path}"
            ) from exc

        if total_rows == 0:
            raise DataValidationError("Dataset is empty")

        report: dict[str, Any] = {
            "file": str(self.file_path),
            "total_rows": total_rows,
            "columns_found": header,
            "missing_columns": missing_columns,
            "unexpected_columns": unexpected_columns,
            "detected_dtypes": detected_dtypes,
            "invalid_timestamps": invalid_timestamps,
            "invalid_numeric_values": invalid_numeric_values,
            "schema_valid": (
                not missing_columns
                and invalid_timestamps == 0
                and all(count == 0 for count in invalid_numeric_values.values())
            ),
        }

        logger.info(
            "Schema validation completed: %s rows",
            total_rows,
        )

        return report
