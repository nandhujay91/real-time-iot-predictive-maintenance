"""Run historical dataset profiling and save the report."""

from pathlib import Path

from iot_predictive_maintenance.core.logging import setup_logging
from iot_predictive_maintenance.validation.dataset_profiler import (
    DatasetProfiler,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    setup_logging(log_directory=project_root / "artifacts" / "logs")

    dataset_path = project_root / "data" / "raw" / "MetroPT3(AirCompressor).csv"

    report_path = project_root / "artifacts" / "reports" / "metropt3_profile.json"

    profiler = DatasetProfiler(
        file_path=dataset_path,
        chunksize=100_000,
        timestamp_column="timestamp",
    )

    report = profiler.profile()
    profiler.save_report(report, report_path)

    print("\n========== DATASET PROFILING RESULTS ==========")
    print("Total rows:", report["total_rows"])
    print("Total columns:", report["total_columns"])
    print("Missing values:", report["missing_values"])
    print(
        "Duplicate rows within chunks:",
        report["duplicate_rows_within_chunks"],
    )
    print("Timestamp:", report["timestamp"])
    print("Numeric statistics:", report["numeric_statistics"])
    print("\nReport saved to:", report_path)


if __name__ == "__main__":
    main()
