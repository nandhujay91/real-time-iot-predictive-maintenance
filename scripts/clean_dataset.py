"""Execute cleaning on the MetroPT-3 dataset."""

from pathlib import Path

from iot_predictive_maintenance.core.logging import setup_logging
from iot_predictive_maintenance.preprocessing.cleaning import (
    SensorDataCleaner,
)


def main() -> None:
    """Run the historical sensor data cleaning pipeline."""

    project_root = Path(__file__).resolve().parents[1]

    setup_logging(log_directory=project_root / "artifacts" / "logs")

    input_path = project_root / "data" / "raw" / "MetroPT3(AirCompressor).csv"

    output_path = project_root / "data" / "processed" / "metropt3_cleaned.csv"

    cleaner = SensorDataCleaner(
        input_path=input_path,
        output_path=output_path,
        chunksize=100_000,
    )

    report = cleaner.clean()

    print("\n========== DATA CLEANING REPORT ==========")

    print("Input file:", report["input_file"])
    print("Output file:", report["output_file"])
    print("Total rows:", report["total_rows"])
    print("Cleaned rows:", report["cleaned_rows"])
    print("Removed rows:", report["removed_rows"])

    print(
        "Invalid timestamp rows:",
        report["invalid_timestamp_rows"],
    )

    print("\nInvalid numeric values:")
    print(report["invalid_numeric_values"])

    print("\nInfinite values replaced:")
    print(report["infinite_values_replaced"])

    print("\n========== CLEANING COMPLETED ==========")


if __name__ == "__main__":
    main()
