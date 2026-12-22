"""Data quality checks for historical industrial sensor datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iot_predictive_maintenance.core.exceptions import DataValidationError
from iot_predictive_maintenance.core.logging import get_logger

logger = get_logger(__name__)


class DataQualityChecker:
    """Perform memory-efficient quality checks on CSV sensor data."""

    def __init__(
        self,
        file_path: Path,
        timestamp_column: str = "timestamp",
        expected_interval_seconds: float = 10.0,
        gap_threshold_seconds: float = 20.0,
        chunksize: int = 100_000,
    ) -> None:
        self.file_path = Path(file_path)
        self.timestamp_column = timestamp_column
        self.expected_interval_seconds = expected_interval_seconds
        self.gap_threshold_seconds = gap_threshold_seconds
        self.chunksize = chunksize

        if not self.file_path.is_file():
            raise DataValidationError(f"Dataset file does not exist: {self.file_path}")

        if self.chunksize <= 0:
            raise ValueError("chunksize must be greater than zero")

        if self.expected_interval_seconds <= 0:
            raise ValueError("Expected interval must be greater than zero")

        if self.gap_threshold_seconds <= 0:
            raise ValueError("Gap threshold must be greater than zero")

        if self.gap_threshold_seconds < self.expected_interval_seconds:
            raise ValueError(
                "Gap threshold must be greater than or equal to the expected interval"
            )

    def check(self) -> dict[str, Any]:
        """Run quality checks and return a structured report."""

        logger.info("Starting data quality checks: %s", self.file_path)

        total_rows = 0
        missing_values: pd.Series | None = None
        invalid_timestamps = 0
        duplicate_timestamps = 0
        non_finite_values: dict[str, int] = {}

        gap_count = 0
        late_interval_count = 0
        negative_intervals = 0
        zero_intervals = 0

        interval_sum = 0.0
        interval_count = 0

        min_interval: float | None = None
        max_interval: float | None = None

        previous_timestamp: pd.Timestamp | None = None

        try:
            for chunk in pd.read_csv(
                self.file_path,
                chunksize=self.chunksize,
            ):
                if self.timestamp_column not in chunk.columns:
                    raise DataValidationError(
                        f"Timestamp column not found: {self.timestamp_column}"
                    )

                total_rows += len(chunk)

                # 1. Missing value checks
                chunk_missing = chunk.isna().sum()

                if missing_values is None:
                    missing_values = chunk_missing
                else:
                    missing_values = missing_values.add(
                        chunk_missing,
                        fill_value=0,
                    )

                # 2. Numeric infinity checks
                numeric_columns = chunk.select_dtypes(include="number").columns

                for column in numeric_columns:
                    values = chunk[column].to_numpy(dtype=float)
                    count = int(np.isinf(values).sum())

                    non_finite_values.setdefault(column, 0)
                    non_finite_values[column] += count

                # 3. Timestamp validation
                timestamps = pd.to_datetime(
                    chunk[self.timestamp_column],
                    errors="coerce",
                )

                invalid_timestamps += int(timestamps.isna().sum())
                valid_timestamps = timestamps.dropna()

                # 4. Duplicate timestamp checks within chunks
                duplicate_timestamps += int(valid_timestamps.duplicated().sum())

                if valid_timestamps.empty:
                    continue

                # 5. Check duplicate at chunk boundary
                if (
                    previous_timestamp is not None
                    and valid_timestamps.iloc[0] == previous_timestamp
                ):
                    duplicate_timestamps += 1

                # 6. Calculate sampling intervals
                intervals = valid_timestamps.diff().dt.total_seconds()

                if previous_timestamp is not None:
                    first_interval = (
                        valid_timestamps.iloc[0] - previous_timestamp
                    ).total_seconds()

                    intervals.iloc[0] = first_interval

                valid_intervals = intervals.dropna()

                if not valid_intervals.empty:
                    # Small timing deviations above expected interval
                    late_interval_count += int(
                        (valid_intervals > self.expected_interval_seconds).sum()
                    )

                    # Significant sampling gaps
                    gap_count += int(
                        (valid_intervals > self.gap_threshold_seconds).sum()
                    )

                    negative_intervals += int((valid_intervals < 0).sum())

                    zero_intervals += int((valid_intervals == 0).sum())

                    interval_sum += float(valid_intervals.sum())
                    interval_count += len(valid_intervals)

                    current_min = float(valid_intervals.min())
                    current_max = float(valid_intervals.max())

                    min_interval = (
                        current_min
                        if min_interval is None
                        else min(min_interval, current_min)
                    )

                    max_interval = (
                        current_max
                        if max_interval is None
                        else max(max_interval, current_max)
                    )

                previous_timestamp = valid_timestamps.iloc[-1]

        except (
            OSError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as exc:
            logger.exception("Data quality checks failed")

            raise DataValidationError(
                f"Unable to check dataset quality: {self.file_path}"
            ) from exc

        if total_rows == 0 or missing_values is None:
            raise DataValidationError("Dataset is empty")

        average_interval = interval_sum / interval_count if interval_count else None

        report: dict[str, Any] = {
            "file": str(self.file_path),
            "total_rows": total_rows,
            "missing_values": {
                column: int(count) for column, count in missing_values.items()
            },
            "invalid_timestamps": invalid_timestamps,
            "duplicate_timestamps_within_chunks_and_boundaries": (duplicate_timestamps),
            "infinite_numeric_values": non_finite_values,
            "sampling": {
                "expected_interval_seconds": (self.expected_interval_seconds),
                "gap_threshold_seconds": self.gap_threshold_seconds,
                "interval_count": interval_count,
                "late_interval_count": late_interval_count,
                "gap_count": gap_count,
                "zero_intervals": zero_intervals,
                "negative_intervals": negative_intervals,
                "average_interval_seconds": average_interval,
                "minimum_interval_seconds": min_interval,
                "maximum_interval_seconds": max_interval,
            },
        }

        logger.info(
            "Data quality checks completed: %s rows",
            total_rows,
        )

        return report
