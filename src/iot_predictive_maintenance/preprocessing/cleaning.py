"""Data cleaning utilities for industrial sensor datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.core.logging import get_logger

logger = get_logger(__name__)


class SensorDataCleaner:
    """Clean historical industrial sensor data in chunks."""

    TIMESTAMP_COLUMN = "timestamp"
    TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

    OPTIONAL_COLUMNS = {
        "Unnamed: 0",
    }

    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        chunksize: int = 100_000,
    ) -> None:
        self.input_path = Path(input_path)
        self.output_path = Path(output_path)
        self.chunksize = chunksize

        if not self.input_path.is_file():
            raise DataValidationError(
                f"Input dataset does not exist: {self.input_path}"
            )

        if self.input_path.resolve() == self.output_path.resolve():
            raise ValueError("Input and output paths must be different")

        if self.chunksize <= 0:
            raise ValueError("chunksize must be greater than zero")

    def clean(self) -> dict[str, Any]:
        """Clean sensor data and save the result as CSV."""

        logger.info(
            "Starting sensor data cleaning: %s",
            self.input_path,
        )

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_rows = 0
        cleaned_rows = 0
        removed_rows = 0
        invalid_timestamp_rows = 0

        invalid_numeric_values: dict[str, int] = {}
        infinite_values: dict[str, int] = {}

        first_chunk = True

        try:
            for chunk in pd.read_csv(
                self.input_path,
                chunksize=self.chunksize,
            ):
                chunk_rows_before_filtering = len(chunk)
                total_rows += chunk_rows_before_filtering

                # Validate required timestamp column.
                if self.TIMESTAMP_COLUMN not in chunk.columns:
                    raise DataValidationError(
                        f"Timestamp column not found: {self.TIMESTAMP_COLUMN}"
                    )

                # Remove the original index column if present.
                chunk = chunk.drop(
                    columns=[
                        column
                        for column in self.OPTIONAL_COLUMNS
                        if column in chunk.columns
                    ],
                    errors="ignore",
                )

                # Parse timestamps using the verified dataset format.
                chunk[self.TIMESTAMP_COLUMN] = pd.to_datetime(
                    chunk[self.TIMESTAMP_COLUMN],
                    format=self.TIMESTAMP_FORMAT,
                    errors="coerce",
                )

                invalid_timestamp_mask = chunk[self.TIMESTAMP_COLUMN].isna()

                invalid_timestamp_rows += int(invalid_timestamp_mask.sum())

                # Convert all remaining columns to numeric.
                numeric_columns = [
                    column
                    for column in chunk.columns
                    if column != self.TIMESTAMP_COLUMN
                ]

                for column in numeric_columns:
                    original_values = chunk[column]

                    converted_values = pd.to_numeric(
                        original_values,
                        errors="coerce",
                    )

                    invalid_count = int(
                        (converted_values.isna() & original_values.notna()).sum()
                    )

                    invalid_numeric_values.setdefault(
                        column,
                        0,
                    )

                    invalid_numeric_values[column] += invalid_count

                    infinite_count = int(
                        np.isinf(
                            converted_values.to_numpy(
                                dtype=float,
                            )
                        ).sum()
                    )

                    infinite_values.setdefault(
                        column,
                        0,
                    )

                    infinite_values[column] += infinite_count

                    chunk[column] = converted_values.replace(
                        [np.inf, -np.inf],
                        np.nan,
                    )

                # Remove rows with invalid timestamps.
                chunk = chunk.loc[~invalid_timestamp_mask].copy()

                removed_rows += chunk_rows_before_filtering - len(chunk)
                cleaned_rows += len(chunk)

                # Write cleaned chunk.
                chunk.to_csv(
                    self.output_path,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    index=False,
                    date_format=self.TIMESTAMP_FORMAT,
                )

                first_chunk = False

        except DataValidationError:
            raise

        except (
            OSError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            KeyError,
            ValueError,
        ) as exc:
            logger.exception("Sensor data cleaning failed")

            raise DataValidationError(
                f"Unable to clean dataset: {self.input_path}"
            ) from exc

        if total_rows == 0:
            raise DataValidationError("Input dataset is empty")

        report: dict[str, Any] = {
            "input_file": str(self.input_path),
            "output_file": str(self.output_path),
            "total_rows": total_rows,
            "cleaned_rows": cleaned_rows,
            "removed_rows": removed_rows,
            "invalid_timestamp_rows": invalid_timestamp_rows,
            "invalid_numeric_values": invalid_numeric_values,
            "infinite_values_replaced": infinite_values,
        }

        logger.info(
            "Data cleaning completed: %s rows retained",
            cleaned_rows,
        )

        return report
