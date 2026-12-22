"""Execute schema validation on the MetroPT-3 dataset."""

from pathlib import Path

from iot_predictive_maintenance.core.logging import setup_logging
from iot_predictive_maintenance.validation.schema_validator import (
    SchemaValidator,
)


def main() -> None:
    """Run and display dataset schema validation."""

    project_root = Path(__file__).resolve().parents[1]

    setup_logging(log_directory=project_root / "artifacts" / "logs")

    dataset_path = project_root / "data" / "raw" / "MetroPT3(AirCompressor).csv"

    validator = SchemaValidator(
        file_path=dataset_path,
        chunksize=100_000,
    )

    report = validator.validate()

    print("\n========== SCHEMA VALIDATION REPORT ==========")

    print("\nTotal rows:", report["total_rows"])
    print("\nColumns found:", report["columns_found"])
    print("\nMissing columns:", report["missing_columns"])
    print("\nUnexpected columns:", report["unexpected_columns"])

    print("\nDetected data types:")
    for column, dtype in report["detected_dtypes"].items():
        print(f"  {column}: {dtype}")

    print("\nInvalid timestamps:", report["invalid_timestamps"])

    print("\nInvalid numeric values:")
    for column, count in report["invalid_numeric_values"].items():
        print(f"  {column}: {count}")

    print("\nSchema valid:", report["schema_valid"])

    print("\n========== SCHEMA VALIDATION COMPLETED ==========")


if __name__ == "__main__":
    main()
