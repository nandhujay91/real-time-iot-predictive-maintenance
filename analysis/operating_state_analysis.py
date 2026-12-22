"""Analyse compressor operating states and sensor behaviour."""

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

TIMESTAMP_COLUMN = "timestamp"
STATE_COLUMN = "COMP"

# Sensors compared between compressor operating states.
SENSOR_COLUMNS = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
)

TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
VALID_STATES = (0, 1)


def generate_operating_state_report(
    input_path: str | Path,
    output_path: str | Path,
    chunksize: int = 100_000,
    gap_threshold_seconds: float = 20.0,
) -> dict[str, Any]:
    """Generate an operating-state report from industrial sensor data.

    COMP = 0 represents a non-operating state.
    COMP = 1 represents an operating state.

    Each valid timestamp interval is attributed to the state observed
    at its beginning. Intervals exceeding the configured gap threshold
    are excluded from duration calculations.

    Rows with an invalid timestamp or operating state break temporal
    continuity. No duration or transition is calculated across such rows.

    Sensor statistics are calculated separately for each operating state.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # 1. Validate input parameters.
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different.")

    if input_path.suffix.lower() != ".csv":
        raise ValueError("Input file must be a CSV file.")

    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero.")

    if not math.isfinite(gap_threshold_seconds) or gap_threshold_seconds <= 0:
        raise ValueError("gap_threshold_seconds must be a finite positive number.")

    # 2. Validate dataset schema.
    available_columns = set(pd.read_csv(input_path, nrows=0).columns)
    required_columns = {TIMESTAMP_COLUMN, STATE_COLUMN}
    missing_columns = required_columns - available_columns

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    selected_sensors = [
        column for column in SENSOR_COLUMNS if column in available_columns
    ]
    columns_to_read = [
        TIMESTAMP_COLUMN,
        STATE_COLUMN,
        *selected_sensors,
    ]

    # 3. Initialise operating-state statistics.
    state_observations: dict[int, int] = {0: 0, 1: 0}
    state_duration_seconds: dict[int, float] = {0: 0.0, 1: 0.0}
    transition_counts: dict[str, int] = {
        "0_to_1": 0,
        "1_to_0": 0,
    }
    run_durations: dict[int, list[float]] = {0: [], 1: []}

    sensor_statistics: dict[int, dict[str, dict[str, float]]] = {
        0: {},
        1: {},
    }

    for state in VALID_STATES:
        for sensor in selected_sensors:
            sensor_statistics[state][sensor] = {
                "count": 0,
                "sum": 0.0,
                "sum_squares": 0.0,
                "min": float("inf"),
                "max": float("-inf"),
            }

    # 4. Initialise timestamp and run tracking.
    previous_timestamp: pd.Timestamp | None = None
    previous_state: int | None = None
    current_run_state: int | None = None
    current_run_duration = 0.0

    total_records = 0
    invalid_timestamps = 0
    invalid_states = 0
    recording_gaps = 0

    def close_current_run() -> None:
        """Store the duration of the current continuous state run."""
        nonlocal current_run_state
        nonlocal current_run_duration

        if current_run_state is not None:
            run_durations[current_run_state].append(current_run_duration)

        current_run_state = None
        current_run_duration = 0.0

    # 5. Process the dataset in chunks.
    for chunk in pd.read_csv(
        input_path,
        usecols=columns_to_read,
        chunksize=chunksize,
    ):
        # Pandas may return usecols in a different order.
        chunk = chunk[columns_to_read]
        total_records += len(chunk)

        chunk[TIMESTAMP_COLUMN] = pd.to_datetime(
            chunk[TIMESTAMP_COLUMN],
            format=TIMESTAMP_FORMAT,
            errors="coerce",
        )
        chunk[STATE_COLUMN] = pd.to_numeric(
            chunk[STATE_COLUMN],
            errors="coerce",
        )

        invalid_timestamps += int(chunk[TIMESTAMP_COLUMN].isna().sum())
        invalid_states += int(
            (chunk[STATE_COLUMN].isna() | ~chunk[STATE_COLUMN].isin(VALID_STATES)).sum()
        )

        for sensor in selected_sensors:
            chunk[sensor] = pd.to_numeric(
                chunk[sensor],
                errors="coerce",
            )

        # 6. Process every row in original order.
        # Invalid rows must remain in this loop so they can break continuity.
        for row in chunk.itertuples(index=False, name=None):
            timestamp = row[0]
            state_value = row[1]

            if (
                pd.isna(timestamp)
                or pd.isna(state_value)
                or state_value not in VALID_STATES
            ):
                close_current_run()
                previous_timestamp = None
                previous_state = None
                continue

            state = int(state_value)
            state_observations[state] += 1

            # 7. Update sensor statistics by operating state.
            for index, sensor in enumerate(selected_sensors, start=2):
                value = row[index]

                if pd.isna(value):
                    continue

                numeric_value = float(value)
                if not math.isfinite(numeric_value):
                    continue

                statistics = sensor_statistics[state][sensor]
                statistics["count"] += 1
                statistics["sum"] += numeric_value
                statistics["sum_squares"] += numeric_value**2
                statistics["min"] = min(statistics["min"], numeric_value)
                statistics["max"] = max(statistics["max"], numeric_value)

            # 8. Initialise the first observation in a continuous segment.
            if previous_timestamp is None:
                current_run_state = state
                previous_timestamp = timestamp
                previous_state = state
                continue

            # 9. Calculate timestamp interval.
            interval_seconds = (timestamp - previous_timestamp).total_seconds()

            if interval_seconds <= 0:
                raise ValueError(
                    "Timestamps must be strictly increasing. "
                    f"Problem detected at {timestamp}."
                )

            # 10. Detect recording gaps.
            if interval_seconds > gap_threshold_seconds:
                recording_gaps += 1
                close_current_run()
                current_run_state = state

            # 11. Process continuous operating intervals.
            elif state != previous_state:
                if previous_state is None:
                    raise RuntimeError("Previous operating state is missing.")

                transition_key = f"{previous_state}_to_{state}"
                transition_counts[transition_key] += 1

                # Attribute the interval to the state at its beginning.
                state_duration_seconds[previous_state] += interval_seconds
                current_run_duration += interval_seconds
                close_current_run()

                current_run_state = state
                current_run_duration = 0.0

            else:
                state_duration_seconds[state] += interval_seconds

                if current_run_state is None:
                    current_run_state = state

                current_run_duration += interval_seconds

            previous_timestamp = timestamp
            previous_state = state

    # Store the final continuous operating run.
    close_current_run()

    # 12. Validate processed observations.
    total_observations = sum(state_observations.values())
    if total_observations == 0:
        raise ValueError("Dataset contains no valid operating-state records.")

    # 13. Calculate sensor statistics by operating state.
    state_report: dict[str, dict[str, Any]] = {}

    for state in VALID_STATES:
        label = "operating" if state == 1 else "not_operating"
        sensor_report: dict[str, dict[str, float | int | None]] = {}

        for sensor, statistics in sensor_statistics[state].items():
            count = int(statistics["count"])

            if count == 0:
                sensor_report[sensor] = {
                    "count": 0,
                    "mean": None,
                    "std": None,
                    "min": None,
                    "max": None,
                }
                continue

            mean = statistics["sum"] / count

            if count > 1:
                variance = (statistics["sum_squares"] - count * mean**2) / (count - 1)
                variance = max(variance, 0.0)
                std = math.sqrt(variance)
            else:
                std = 0.0

            sensor_report[sensor] = {
                "count": count,
                "mean": mean,
                "std": std,
                "min": statistics["min"],
                "max": statistics["max"],
            }

        durations = run_durations[state]
        state_report[label] = {
            "state_value": state,
            "observations": state_observations[state],
            "percentage": state_observations[state] / total_observations * 100,
            "continuous_duration_seconds": state_duration_seconds[state],
            "recorded_runs": len(durations),
            "average_run_duration_seconds": (
                sum(durations) / len(durations) if durations else 0.0
            ),
            "minimum_run_duration_seconds": min(durations) if durations else 0.0,
            "maximum_run_duration_seconds": max(durations) if durations else 0.0,
            "sensor_statistics": sensor_report,
        }

    # 14. Build final report.
    report: dict[str, Any] = {
        "dataset": input_path.name,
        "total_records": total_records,
        "valid_state_observations": total_observations,
        "invalid_timestamps": invalid_timestamps,
        "invalid_states": invalid_states,
        "gap_threshold_seconds": gap_threshold_seconds,
        "recording_gaps_detected": recording_gaps,
        "state_definitions": {
            "0": "not_operating",
            "1": "operating",
        },
        "state_analysis": state_report,
        "state_transitions": {
            "total": sum(transition_counts.values()),
            "counts": transition_counts,
        },
        "sensor_columns_analysed": selected_sensors,
        "duration_method": (
            "Intervals between consecutive valid observations are attributed "
            "to the state at the beginning of each interval. Intervals "
            "exceeding the gap threshold are excluded. Rows with invalid "
            "timestamps or operating states break temporal continuity."
        ),
    }

    # 15. Save JSON report.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    return report
