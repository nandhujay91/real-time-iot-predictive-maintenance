"""Execute data quality checks on the MetroPT-3 dataset."""

from pathlib import Path

from iot_predictive_maintenance.core.logging import setup_logging
from iot_predictive_maintenance.validation.data_quality import (
    DataQualityChecker,
)


def main() -> None:
    """Run and display historical dataset quality checks."""

    project_root = Path(__file__).resolve().parents[1]

    setup_logging(log_directory=project_root / "artifacts" / "logs")

    dataset_path = project_root / "data" / "raw" / "MetroPT3(AirCompressor).csv"

    checker = DataQualityChecker(
        file_path=dataset_path,
        timestamp_column="timestamp",
        expected_interval_seconds=10.0,
        gap_threshold_seconds=20.0,
        chunksize=100_000,
    )

    report = checker.check()

    print("\n========== DATA QUALITY REPORT ==========")

    print("\n--- Dataset ---")
    print("File:", report["file"])
    print("Total rows:", report["total_rows"])

    print("\n--- Missing Values ---")
    print(report["missing_values"])

    print("\n--- Timestamp Validation ---")
    print("Invalid timestamps:", report["invalid_timestamps"])
    print(
        "Duplicate timestamps:",
        report["duplicate_timestamps_within_chunks_and_boundaries"],
    )

    print("\n--- Numeric Validation ---")
    print(
        "Infinite numeric values:",
        report["infinite_numeric_values"],
    )

    print("\n--- Sampling Validation ---")
    sampling = report["sampling"]

    print(
        "Expected interval (seconds):",
        sampling["expected_interval_seconds"],
    )
    print(
        "Gap threshold (seconds):",
        sampling["gap_threshold_seconds"],
    )
    print("Total intervals:", sampling["interval_count"])
    print("Late intervals:", sampling["late_interval_count"])
    print("Significant gaps:", sampling["gap_count"])
    print("Zero intervals:", sampling["zero_intervals"])
    print("Negative intervals:", sampling["negative_intervals"])
    print(
        "Average interval (seconds):",
        sampling["average_interval_seconds"],
    )
    print(
        "Minimum interval (seconds):",
        sampling["minimum_interval_seconds"],
    )
    print(
        "Maximum interval (seconds):",
        sampling["maximum_interval_seconds"],
    )

    print("\n========== VALIDATION COMPLETED ==========")


if __name__ == "__main__":
    main()
