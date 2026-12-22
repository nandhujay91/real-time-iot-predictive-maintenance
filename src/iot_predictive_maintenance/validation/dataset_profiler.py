"""Dataset profiling utilities for historical industrial sensor data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.core.logging import get_logger

logger = get_logger(__name__)


class DatasetProfiler:
    """Profile large CSV datasets using memory-efficient chunked reading."""

    def __init__(
        self,
        file_path: Path,
        chunksize: int = 100_000,
        timestamp_column: str = "timestamp",
    ) -> None:
        self.file_path = Path(file_path)
        self.chunksize = chunksize
        self.timestamp_column = timestamp_column

        if self.chunksize <= 0:
            raise ValueError("chunksize must be greater than zero")

        if not self.file_path.is_file():
            raise DataValidationError(f"Dataset file does not exist: {self.file_path}")

        if self.file_path.suffix.lower() != ".csv":
            raise DataValidationError("Only CSV files are supported")

    def profile(self) -> dict[str, Any]:
        """Generate a dataset profile without loading the entire CSV."""

        logger.info("Starting dataset profiling: %s", self.file_path)

        total_rows = 0
        total_duplicates_within_chunks = 0
        missing_values: pd.Series | None = None
        column_names: list[str] = []

        numeric_stats: dict[str, dict[str, int | float | None]] = {}

        timestamp_min: pd.Timestamp | None = None
        timestamp_max: pd.Timestamp | None = None
        previous_timestamp: pd.Timestamp | None = None

        out_of_order_transitions = 0
        invalid_timestamps = 0

        try:
            for chunk in pd.read_csv(
                self.file_path,
                chunksize=self.chunksize,
            ):
                if not column_names:
                    column_names = chunk.columns.tolist()

                    if self.timestamp_column not in column_names:
                        raise DataValidationError(
                            f"Timestamp column not found: {self.timestamp_column}"
                        )

                    numeric_columns = chunk.select_dtypes(include="number").columns

                    for column in numeric_columns:
                        numeric_stats[column] = {
                            "count": 0,
                            "sum": 0.0,
                            "min": None,
                            "max": None,
                        }

                elif chunk.columns.tolist() != column_names:
                    raise DataValidationError(
                        "CSV column structure changed between chunks"
                    )

                total_rows += len(chunk)

                # Missing-value statistics.
                chunk_missing = chunk.isna().sum()

                if missing_values is None:
                    missing_values = chunk_missing
                else:
                    missing_values = missing_values.add(
                        chunk_missing,
                        fill_value=0,
                    )

                # Duplicate rows within each chunk.
                total_duplicates_within_chunks += int(chunk.duplicated().sum())

                # Numeric statistics.
                for column, stats in numeric_stats.items():
                    values = chunk[column].dropna()

                    if values.empty:
                        continue

                    current_count = int(values.count())
                    current_sum = float(values.sum())
                    current_min = float(values.min())
                    current_max = float(values.max())

                    previous_count = stats["count"]
                    previous_sum = stats["sum"]
                    previous_min = stats["min"]
                    previous_max = stats["max"]

                    if not isinstance(previous_count, int):
                        raise DataValidationError(
                            f"Invalid count accumulator for {column}"
                        )

                    if not isinstance(previous_sum, (int, float)):
                        raise DataValidationError(
                            f"Invalid sum accumulator for {column}"
                        )

                    stats["count"] = previous_count + current_count
                    stats["sum"] = previous_sum + current_sum

                    stats["min"] = (
                        current_min
                        if previous_min is None
                        else min(float(previous_min), current_min)
                    )

                    stats["max"] = (
                        current_max
                        if previous_max is None
                        else max(float(previous_max), current_max)
                    )

                # Timestamp validation.
                timestamps = pd.to_datetime(
                    chunk[self.timestamp_column],
                    errors="coerce",
                )

                invalid_timestamps += int(timestamps.isna().sum())

                valid_timestamps = timestamps.dropna()

                if valid_timestamps.empty:
                    continue

                chunk_min = valid_timestamps.min()
                chunk_max = valid_timestamps.max()

                if timestamp_min is None:
                    timestamp_min = chunk_min
                else:
                    timestamp_min = min(timestamp_min, chunk_min)

                if timestamp_max is None:
                    timestamp_max = chunk_max
                else:
                    timestamp_max = max(timestamp_max, chunk_max)

                # Check ordering within the current chunk.
                out_of_order_transitions += int(
                    (valid_timestamps.diff().dropna() < pd.Timedelta(0)).sum()
                )

                # Check ordering across chunk boundaries.
                first_timestamp = valid_timestamps.iloc[0]

                if (
                    previous_timestamp is not None
                    and first_timestamp < previous_timestamp
                ):
                    out_of_order_transitions += 1

                previous_timestamp = valid_timestamps.iloc[-1]

        except DataValidationError:
            raise

        except (
            OSError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
            KeyError,
        ) as exc:
            logger.exception("Dataset profiling failed")

            raise DataValidationError(
                f"Unable to profile dataset: {self.file_path}"
            ) from exc

        if total_rows == 0 or missing_values is None:
            raise DataValidationError("Dataset is empty")

        # Calculate final numeric statistics.
        for stats in numeric_stats.values():
            count = stats["count"]
            total_sum = stats["sum"]

            if not isinstance(count, int):
                raise DataValidationError(
                    "Invalid numeric count in profiling statistics"
                )

            if not isinstance(total_sum, (int, float)):
                raise DataValidationError("Invalid numeric sum in profiling statistics")

            stats["mean"] = float(total_sum) / count if count > 0 else None

            del stats["sum"]

        profile_report: dict[str, Any] = {
            "file": str(self.file_path),
            "file_size_bytes": self.file_path.stat().st_size,
            "total_rows": total_rows,
            "total_columns": len(column_names),
            "columns": column_names,
            "missing_values": {
                column: int(count) for column, count in missing_values.items()
            },
            "duplicate_rows_within_chunks": (total_duplicates_within_chunks),
            "timestamp": {
                "column": self.timestamp_column,
                "minimum": (
                    timestamp_min.isoformat() if timestamp_min is not None else None
                ),
                "maximum": (
                    timestamp_max.isoformat() if timestamp_max is not None else None
                ),
                "invalid_count": invalid_timestamps,
                "out_of_order_transitions": (out_of_order_transitions),
            },
            "numeric_statistics": numeric_stats,
        }

        logger.info(
            "Dataset profiling completed: %s rows, %s columns",
            total_rows,
            len(column_names),
        )

        return profile_report

    @staticmethod
    def save_report(
        report: dict[str, Any],
        output_path: Path,
    ) -> None:
        """Save the profiling report as JSON."""

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

        logger.info(
            "Dataset profile report saved: %s",
            output_path,
        )
