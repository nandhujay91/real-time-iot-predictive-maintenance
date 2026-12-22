"""Chunk-based time-series analysis of industrial sensor timestamps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def generate_time_series_report(
    input_path: str | Path,
    output_path: str | Path,
    chunksize: int = 100_000,
    expected_interval_seconds: float = 10.0,
    gap_threshold_seconds: float = 20.0,
    interval_tolerance_seconds: float = 0.001,
) -> dict[str, Any]:
    """Analyze timestamp quality and sampling intervals across CSV chunks."""

    source = Path(input_path)
    destination = Path(output_path)

    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    if expected_interval_seconds <= 0:
        raise ValueError("expected_interval_seconds must be greater than zero")

    if gap_threshold_seconds <= 0:
        raise ValueError("gap_threshold_seconds must be greater than zero")

    if interval_tolerance_seconds < 0:
        raise ValueError("interval_tolerance_seconds cannot be negative")

    total_rows = 0
    valid_timestamps = 0
    invalid_timestamps = 0
    interval_count = 0
    out_of_order_count = 0
    zero_interval_count = 0
    negative_interval_count = 0
    expected_interval_count = 0
    early_interval_count = 0
    late_interval_count = 0
    gap_count = 0

    interval_sum = 0.0
    minimum_interval: float | None = None
    maximum_interval: float | None = None
    previous_timestamp: pd.Timestamp | None = None

    for chunk in pd.read_csv(source, chunksize=chunksize):
        total_rows += len(chunk)

        if "timestamp" not in chunk.columns:
            raise ValueError("Dataset must contain a 'timestamp' column")

        timestamps = pd.to_datetime(
            chunk["timestamp"],
            errors="coerce",
        )

        invalid_timestamps += int(timestamps.isna().sum())

        valid = timestamps.dropna()
        valid_timestamps += len(valid)

        if valid.empty:
            continue

        if previous_timestamp is not None:
            valid = pd.concat(
                [pd.Series([previous_timestamp]), valid],
                ignore_index=True,
            )

        intervals = valid.diff().dt.total_seconds().dropna()

        if intervals.empty:
            previous_timestamp = valid.iloc[-1]
            continue

        interval_count += len(intervals)

        out_of_order_count += int((intervals < 0).sum())
        zero_interval_count += int((intervals == 0).sum())
        negative_interval_count += int((intervals < 0).sum())

        positive_intervals = intervals[intervals > 0]

        expected = (
            positive_intervals - expected_interval_seconds
        ).abs() <= interval_tolerance_seconds

        expected_interval_count += int(expected.sum())

        early_interval_count += int(
            (
                positive_intervals
                < expected_interval_seconds - interval_tolerance_seconds
            ).sum()
        )

        late_interval_count += int(
            (
                positive_intervals
                > expected_interval_seconds + interval_tolerance_seconds
            ).sum()
        )

        gap_count += int((positive_intervals > gap_threshold_seconds).sum())

        if not intervals.empty:
            chunk_minimum = float(intervals.min())
            chunk_maximum = float(intervals.max())

            minimum_interval = (
                chunk_minimum
                if minimum_interval is None
                else min(minimum_interval, chunk_minimum)
            )

            maximum_interval = (
                chunk_maximum
                if maximum_interval is None
                else max(maximum_interval, chunk_maximum)
            )

            interval_sum += float(intervals.sum())

        previous_timestamp = valid.iloc[-1]

    if total_rows == 0:
        raise ValueError("Dataset is empty")

    average_interval = interval_sum / interval_count if interval_count else None

    report = {
        "dataset": str(source),
        "total_rows": total_rows,
        "timestamp_quality": {
            "valid_timestamps": valid_timestamps,
            "invalid_timestamps": invalid_timestamps,
            "out_of_order_intervals": out_of_order_count,
        },
        "sampling_intervals": {
            "interval_count": interval_count,
            "expected_interval_seconds": expected_interval_seconds,
            "gap_threshold_seconds": gap_threshold_seconds,
            "minimum_interval_seconds": minimum_interval,
            "maximum_interval_seconds": maximum_interval,
            "average_interval_seconds": average_interval,
            "expected_interval_count": expected_interval_count,
            "early_interval_count": early_interval_count,
            "late_interval_count": late_interval_count,
            "zero_interval_count": zero_interval_count,
            "negative_interval_count": negative_interval_count,
            "gap_count": gap_count,
        },
    }

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report
