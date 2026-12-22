"""Run correlation analysis on the cleaned MetroPT3 dataset."""

from pathlib import Path

from analysis.correlation_analysis import generate_correlation_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "metropt3_cleaned.csv"

OUTPUT_PATH = PROJECT_ROOT / "reports" / "eda" / "correlation_report.json"


def main() -> None:
    """Execute correlation analysis and display a summary."""
    report = generate_correlation_report(
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH,
        chunksize=100_000,
        strong_correlation_threshold=0.70,
    )

    print("\nCORRELATION ANALYSIS COMPLETED")
    print("-" * 45)

    print(f"Total rows: {report['total_rows']:,}")
    print(f"Sensors analyzed: {report['sensor_count']}")
    print(f"Total correlation pairs: {report['total_correlation_pairs']}")
    print(f"Strong correlations: {len(report['strong_correlations'])}")

    print("\nTOP 10 CORRELATION PAIRS")

    for pair in report["ranked_correlation_pairs"][:10]:
        print(
            f"{pair['sensor_a']} <-> {pair['sensor_b']}: "
            f"Pearson={pair['pearson_correlation']:.4f}, "
            f"Spearman={pair['spearman_correlation']:.4f}"
        )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
