"""Orchestrate the exploratory data analysis workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from analysis.correlation_analysis import generate_correlation_report
from analysis.operating_state_analysis import generate_operating_state_report
from analysis.recording_segments import generate_recording_segments
from analysis.sensor_analysis import generate_sensor_summary
from analysis.sensor_relationship_analysis import (
    generate_sensor_relationship_report,
)
from analysis.time_series_analysis import generate_time_series_report


def run_all_eda(
    input_path: Path,
    output_dir: Path,
    chunksize: int = 100_000,
    sample_size: int = 50_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run all EDA modules and generate their individual reports."""

    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_directory = output_dir / "sensor_relationships"
    plot_directory.mkdir(parents=True, exist_ok=True)

    print("\nStarting exploratory data analysis...")
    print(f"Input dataset: {input_path}")
    print(f"Output directory: {output_dir}")

    results: dict[str, Any] = {}

    print("\n[1/6] Running sensor analysis...")
    results["sensor_analysis"] = generate_sensor_summary(
        input_path,
        output_dir / "sensor_summary.json",
        chunksize=chunksize,
    )

    print("\n[2/6] Running time-series analysis...")
    results["time_series_analysis"] = generate_time_series_report(
        input_path,
        output_dir / "time_series_report.json",
        chunksize=chunksize,
    )

    print("\n[3/6] Running recording segmentation...")
    results["recording_segments"] = generate_recording_segments(
        input_path,
        output_dir / "recording_segments_report.json",
        chunksize=chunksize,
    )

    print("\n[4/6] Running correlation analysis...")
    results["correlation_analysis"] = generate_correlation_report(
        input_path,
        output_dir / "correlation_report.json",
        chunksize=chunksize,
    )

    print("\n[5/6] Running sensor relationship analysis...")
    results["sensor_relationship_analysis"] = generate_sensor_relationship_report(
        input_path,
        output_dir / "sensor_relationship_report.json",
        plot_directory,
        sample_size=sample_size,
        random_state=random_state,
    )

    print("\n[6/6] Running operating-state analysis...")
    results["operating_state_analysis"] = generate_operating_state_report(
        input_path,
        output_dir / "operating_state_report.json",
        chunksize=chunksize,
    )

    print("\n" + "=" * 60)
    print("EDA WORKFLOW COMPLETED")
    print("=" * 60)
    print(f"Reports directory: {output_dir}")
    print(f"Relationship plots: {plot_directory}")
    print(f"Completed modules: {len(results)}")

    return results


def main() -> None:
    """Parse command-line arguments and execute the EDA workflow."""

    parser = argparse.ArgumentParser(
        description="Run the MetroPT3 exploratory data analysis workflow."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/metropt3_cleaned.csv"),
        help="Path to the cleaned MetroPT3 CSV dataset.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/eda"),
        help="Directory for generated EDA reports and plots.",
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=100_000,
        help="Number of CSV rows processed per chunk.",
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=50_000,
        help="Sample size used for sensor relationship plots.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )

    args = parser.parse_args()

    run_all_eda(
        input_path=args.input,
        output_dir=args.output_dir,
        chunksize=args.chunksize,
        sample_size=args.sample_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
