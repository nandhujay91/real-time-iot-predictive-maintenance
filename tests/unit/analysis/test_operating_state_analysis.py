"""Unit tests for compressor operating-state analysis."""

import json
from pathlib import Path

import pandas as pd
import pytest

from analysis.operating_state_analysis import generate_operating_state_report


def write_dataset(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write a small sensor dataset for a unit test."""
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_calculates_state_observations_percentages_and_transitions(
    tmp_path: Path,
) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 0},
            {"timestamp": "2025-01-01 00:00:10", "COMP": 0},
            {"timestamp": "2025-01-01 00:00:20", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:30", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:40", "COMP": 0},
        ],
    )

    report = generate_operating_state_report(
        input_path,
        tmp_path / "report.json",
        chunksize=2,
    )

    assert report["total_records"] == 5
    assert report["valid_state_observations"] == 5
    assert report["state_analysis"]["not_operating"]["observations"] == 3
    assert report["state_analysis"]["operating"]["observations"] == 2
    assert report["state_analysis"]["not_operating"]["percentage"] == pytest.approx(
        60.0
    )
    assert report["state_analysis"]["operating"]["percentage"] == pytest.approx(40.0)
    assert report["state_transitions"] == {
        "total": 2,
        "counts": {"0_to_1": 1, "1_to_0": 1},
    }


def test_attributes_transition_interval_to_previous_state(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 0},
            {"timestamp": "2025-01-01 00:00:10", "COMP": 1},
        ],
    )

    report = generate_operating_state_report(input_path, tmp_path / "report.json")

    assert (
        report["state_analysis"]["not_operating"]["continuous_duration_seconds"] == 10.0
    )
    assert report["state_analysis"]["operating"]["continuous_duration_seconds"] == 0.0
    assert (
        report["state_analysis"]["not_operating"]["maximum_run_duration_seconds"]
        == 10.0
    )


def test_recording_gap_is_excluded_from_duration_and_breaks_run(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:10", "COMP": 1},
            {"timestamp": "2025-01-01 00:01:00", "COMP": 1},
            {"timestamp": "2025-01-01 00:01:10", "COMP": 1},
        ],
    )

    report = generate_operating_state_report(
        input_path,
        tmp_path / "report.json",
        gap_threshold_seconds=20.0,
    )

    operating = report["state_analysis"]["operating"]
    assert report["recording_gaps_detected"] == 1
    assert operating["continuous_duration_seconds"] == 20.0
    assert operating["recorded_runs"] == 2
    assert operating["average_run_duration_seconds"] == 10.0


def test_preserves_state_tracking_across_chunk_boundaries(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:10", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:20", "COMP": 0},
            {"timestamp": "2025-01-01 00:00:30", "COMP": 0},
        ],
    )

    report = generate_operating_state_report(
        input_path,
        tmp_path / "report.json",
        chunksize=2,
    )

    assert report["state_transitions"]["total"] == 1
    assert report["state_transitions"]["counts"]["1_to_0"] == 1
    assert report["state_analysis"]["operating"]["continuous_duration_seconds"] == 20.0
    assert (
        report["state_analysis"]["not_operating"]["continuous_duration_seconds"] == 10.0
    )


def test_calculates_sensor_statistics_separately_by_state(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 0, "TP2": 2.0},
            {"timestamp": "2025-01-01 00:00:10", "COMP": 0, "TP2": 4.0},
            {"timestamp": "2025-01-01 00:00:20", "COMP": 1, "TP2": 10.0},
            {"timestamp": "2025-01-01 00:00:30", "COMP": 1, "TP2": 14.0},
        ],
    )

    report = generate_operating_state_report(input_path, tmp_path / "report.json")

    stopped = report["state_analysis"]["not_operating"]["sensor_statistics"]["TP2"]
    running = report["state_analysis"]["operating"]["sensor_statistics"]["TP2"]
    assert stopped["count"] == 2
    assert stopped["mean"] == pytest.approx(3.0)
    assert stopped["min"] == 2.0
    assert stopped["max"] == 4.0
    assert running["count"] == 2
    assert running["mean"] == pytest.approx(12.0)


def test_missing_optional_sensor_columns_are_supported(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 0},
            {"timestamp": "2025-01-01 00:00:10", "COMP": 1},
        ],
    )

    report = generate_operating_state_report(input_path, tmp_path / "report.json")

    assert report["sensor_columns_analysed"] == []
    assert report["state_analysis"]["operating"]["sensor_statistics"] == {}


def test_invalid_timestamps_and_states_are_counted(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:00", "COMP": 0},
            {"timestamp": "not-a-timestamp", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:20", "COMP": "invalid"},
            {"timestamp": "2025-01-01 00:00:30", "COMP": 1},
        ],
    )

    report = generate_operating_state_report(input_path, tmp_path / "report.json")

    assert report["total_records"] == 4
    assert report["invalid_timestamps"] == 1
    assert report["invalid_states"] == 1
    assert report["valid_state_observations"] == 2


def test_reorders_columns_when_reading_csv(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {
                "TP2": 2.5,
                "COMP": 1,
                "timestamp": "2025-01-01 00:00:00",
            },
            {
                "TP2": 3.5,
                "COMP": 1,
                "timestamp": "2025-01-01 00:00:10",
            },
        ],
    )

    report = generate_operating_state_report(input_path, tmp_path / "report.json")

    assert (
        report["state_analysis"]["operating"]["sensor_statistics"]["TP2"]["mean"] == 3.0
    )


def test_writes_valid_json_report(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [{"timestamp": "2025-01-01 00:00:00", "COMP": 1}],
    )
    output_path = tmp_path / "nested" / "report.json"

    generate_operating_state_report(input_path, output_path)

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_report["valid_state_observations"] == 1


def test_raises_error_when_required_column_is_missing(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [{"timestamp": "2025-01-01 00:00:00", "TP2": 1.0}],
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        generate_operating_state_report(input_path, tmp_path / "report.json")


def test_raises_error_when_dataset_has_no_valid_states(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [{"timestamp": "2025-01-01 00:00:00", "COMP": 2}],
    )

    with pytest.raises(ValueError, match="no valid operating-state records"):
        generate_operating_state_report(input_path, tmp_path / "report.json")


def test_raises_error_for_non_increasing_timestamps(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [
            {"timestamp": "2025-01-01 00:00:10", "COMP": 1},
            {"timestamp": "2025-01-01 00:00:00", "COMP": 1},
        ],
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        generate_operating_state_report(input_path, tmp_path / "report.json")


@pytest.mark.parametrize("chunksize", [0, -1])
def test_rejects_non_positive_chunksize(tmp_path: Path, chunksize: int) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [{"timestamp": "2025-01-01 00:00:00", "COMP": 1}],
    )

    with pytest.raises(ValueError, match="chunksize"):
        generate_operating_state_report(
            input_path,
            tmp_path / "report.json",
            chunksize=chunksize,
        )


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("inf"), float("nan")])
def test_rejects_invalid_gap_threshold(tmp_path: Path, threshold: float) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [{"timestamp": "2025-01-01 00:00:00", "COMP": 1}],
    )

    with pytest.raises(ValueError, match="gap_threshold_seconds"):
        generate_operating_state_report(
            input_path,
            tmp_path / "report.json",
            gap_threshold_seconds=threshold,
        )


def test_rejects_missing_input_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        generate_operating_state_report(
            tmp_path / "missing.csv",
            tmp_path / "report.json",
        )


def test_rejects_input_and_output_as_same_file(tmp_path: Path) -> None:
    input_path = write_dataset(
        tmp_path / "sensors.csv",
        [{"timestamp": "2025-01-01 00:00:00", "COMP": 1}],
    )

    with pytest.raises(ValueError, match="must be different"):
        generate_operating_state_report(input_path, input_path)


def test_rejects_non_csv_input(tmp_path: Path) -> None:
    input_path = tmp_path / "sensors.txt"
    input_path.write_text("timestamp,COMP\n2025-01-01 00:00:00,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="CSV"):
        generate_operating_state_report(input_path, tmp_path / "report.json")
