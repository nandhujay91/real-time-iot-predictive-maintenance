"""Identify continuous recording segments in industrial sensor data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

TIMESTAMP_COLUMN = "timestamp"
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def generate_recording_segments(
    input_path: str | Path,
    output_path: str | Path,
    chunksize: int = 100_000,
    gap_threshold_seconds: float = 20.0,
) -> dict[str, Any]:
    """Identify continuous recording segments from timestamp data.

    A new segment starts whenever the interval between consecutive
    valid timestamps exceeds the configured gap threshold.

    Args:
        input_path: Path to the cleaned sensor CSV file.
        output_path: Destination for the JSON report.
        chunksize: Number of CSV rows processed per chunk.
        gap_threshold_seconds: Maximum allowed interval within a segment.

    Returns:
        A dictionary containing segment statistics and segment details.

    Raises:
        FileNotFoundError: If the input CSV does not exist.
        ValueError: If configuration values are invalid, the timestamp
            column is missing, timestamps are not strictly increasing,
            or no valid timestamps are found.
    """
    source = Path(input_path)
    destination = Path(output_path)

    if not source.is_file():
        raise FileNotFoundError(f"Input dataset not found: {source}")

    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero.")

    if gap_threshold_seconds <= 0:
        raise ValueError("gap_threshold_seconds must be greater than zero.")

    if source.resolve() == destination.resolve():
        raise ValueError("Input and output paths must be different.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    segments: list[dict[str, Any]] = []

    previous_timestamp: pd.Timestamp | None = None
    segment_start: pd.Timestamp | None = None
    segment_end: pd.Timestamp | None = None

    segment_id = 1
    segment_rows = 0
    total_rows = 0
    invalid_timestamps = 0
    gap_count = 0

    for chunk in pd.read_csv(
        source,
        usecols=[TIMESTAMP_COLUMN],
        chunksize=chunksize,
    ):
        total_rows += len(chunk)

        # Parse timestamps using the verified dataset format.
        timestamps = pd.to_datetime(
            chunk[TIMESTAMP_COLUMN],
            format=TIMESTAMP_FORMAT,
            errors="coerce",
        )

        invalid_timestamps += int(timestamps.isna().sum())

        # Ignore invalid timestamps while preserving valid observations.
        timestamps = timestamps.dropna()

        for timestamp in timestamps:
            current_timestamp = pd.Timestamp(timestamp)

            if previous_timestamp is not None:
                interval = (current_timestamp - previous_timestamp).total_seconds()

                if interval <= 0:
                    raise ValueError(
                        "Timestamps must be strictly increasing. "
                        f"Problem detected at {current_timestamp}."
                    )

                if interval > gap_threshold_seconds:
                    if segment_start is None or segment_end is None:
                        raise RuntimeError("Unexpected missing segment boundaries.")

                    segments.append(
                        {
                            "segment_id": segment_id,
                            "rows": segment_rows,
                            "start": segment_start.isoformat(),
                            "end": segment_end.isoformat(),
                            "duration_seconds": (
                                segment_end - segment_start
                            ).total_seconds(),
                        }
                    )

                    gap_count += 1
                    segment_id += 1
                    segment_rows = 0
                    segment_start = current_timestamp

            if segment_start is None:
                segment_start = current_timestamp

            segment_end = current_timestamp
            segment_rows += 1
            previous_timestamp = current_timestamp

    # Finalize the last recording segment.
    if segment_rows > 0:
        if segment_start is None or segment_end is None:
            raise RuntimeError("Unable to determine final segment boundaries.")

        segments.append(
            {
                "segment_id": segment_id,
                "rows": segment_rows,
                "start": segment_start.isoformat(),
                "end": segment_end.isoformat(),
                "duration_seconds": (segment_end - segment_start).total_seconds(),
            }
        )

    if not segments:
        raise ValueError("No valid timestamps found in the input dataset.")

    row_counts = [segment["rows"] for segment in segments]
    durations = [segment["duration_seconds"] for segment in segments]

    report: dict[str, Any] = {
        "dataset": str(source),
        "total_rows": total_rows,
        "valid_timestamps": sum(row_counts),
        "invalid_timestamps": invalid_timestamps,
        "gap_threshold_seconds": gap_threshold_seconds,
        "total_gaps": gap_count,
        "total_segments": len(segments),
        "segment_statistics": {
            "minimum_rows": min(row_counts),
            "maximum_rows": max(row_counts),
            "average_rows": sum(row_counts) / len(row_counts),
            "minimum_duration_seconds": min(durations),
            "maximum_duration_seconds": max(durations),
            "average_duration_seconds": (sum(durations) / len(durations)),
        },
        "segments": segments,
    }

    with destination.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report
