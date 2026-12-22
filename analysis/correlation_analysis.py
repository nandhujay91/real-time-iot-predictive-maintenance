"""Analyze correlations between industrial sensor measurements."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, cast

import pandas as pd

TIMESTAMP_COLUMN = "timestamp"


def generate_correlation_report(
    input_path: str | Path,
    output_path: str | Path,
    chunksize: int = 100_000,
    strong_correlation_threshold: float = 0.70,
) -> dict[str, Any]:
    """Generate Pearson and Spearman sensor correlation reports.

    Args:
        input_path: Path to the cleaned sensor CSV file.
        output_path: Destination for the JSON report.
        chunksize: Number of rows processed per CSV chunk.
        strong_correlation_threshold: Absolute correlation threshold
            used to identify strong relationships.

    Returns:
        A dictionary containing correlation matrices and ranked pairs.

    Raises:
        FileNotFoundError: If the input dataset does not exist.
        ValueError: If configuration values are invalid, the dataset
            is empty, or insufficient usable numeric columns exist.
    """
    source = Path(input_path)
    destination = Path(output_path)

    # Validate input file.
    if not source.is_file():
        raise FileNotFoundError(f"Input dataset not found: {source}")

    # Validate configuration.
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero.")

    if not 0 < strong_correlation_threshold <= 1:
        raise ValueError("strong_correlation_threshold must be between 0 and 1.")

    if source.resolve() == destination.resolve():
        raise ValueError("Input and output paths must be different.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    # Read the dataset in chunks and normalize numeric sensor values.
    chunks: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        source,
        chunksize=chunksize,
    ):
        sensor_columns = [
            column for column in chunk.columns if column != TIMESTAMP_COLUMN
        ]

        if not sensor_columns:
            raise ValueError("No sensor columns found in the dataset.")

        numeric_chunk = chunk[sensor_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        # Replace positive and negative infinity with missing values.
        numeric_chunk = numeric_chunk.replace(
            [float("inf"), float("-inf")],
            float("nan"),
        )

        chunks.append(numeric_chunk)

    # Handle datasets with headers but no data rows.
    if not chunks:
        raise ValueError("Input dataset is empty.")

    sensor_data = pd.concat(
        chunks,
        ignore_index=True,
    )

    # Handle empty data after concatenation.
    if sensor_data.empty:
        raise ValueError("Input dataset is empty.")

    # Remove columns without sufficient observations or variation.
    usable_columns = [
        column
        for column in sensor_data.columns
        if sensor_data[column].count() >= 2
        and sensor_data[column].nunique(dropna=True) > 1
    ]

    if len(usable_columns) < 2:
        raise ValueError("At least two variable numeric sensor columns are required.")

    sensor_data = sensor_data[usable_columns]

    # Calculate Pearson and Spearman correlation matrices.
    pearson_matrix = sensor_data.corr(method="pearson")
    spearman_matrix = sensor_data.corr(method="spearman")

    # Extract unique sensor pairs without diagonal duplicates.
    correlation_pairs: list[dict[str, Any]] = []

    for sensor_a, sensor_b in combinations(usable_columns, 2):
        pearson_value = pearson_matrix.loc[sensor_a, sensor_b]
        spearman_value = spearman_matrix.loc[sensor_a, sensor_b]

        # Skip pairs where correlation cannot be calculated.
        if pd.isna(pearson_value) or pd.isna(spearman_value):
            continue

        pearson_correlation = float(cast(float, pearson_value))
        spearman_correlation = float(cast(float, spearman_value))

        correlation_pairs.append(
            {
                "sensor_a": sensor_a,
                "sensor_b": sensor_b,
                "pearson_correlation": pearson_correlation,
                "spearman_correlation": spearman_correlation,
                "absolute_pearson_correlation": abs(pearson_correlation),
            }
        )

    # Rank pairs by absolute Pearson correlation.
    correlation_pairs.sort(
        key=lambda pair: pair["absolute_pearson_correlation"],
        reverse=True,
    )

    # Identify strong positive and negative correlations.
    strong_correlations = [
        pair
        for pair in correlation_pairs
        if pair["absolute_pearson_correlation"] >= strong_correlation_threshold
    ]

    def matrix_to_dict(
        matrix: pd.DataFrame,
    ) -> dict[str, dict[str, float | None]]:
        """Convert a correlation matrix into JSON-compatible values."""
        result: dict[str, dict[str, float | None]] = {}

        for column in matrix.columns:
            column_name = str(column)

            result[column_name] = {
                str(row): (None if pd.isna(value) else float(cast(float, value)))
                for row, value in matrix[column].items()
            }

        return result

    # Build the final correlation report.
    report: dict[str, Any] = {
        "dataset": str(source),
        "total_rows": len(sensor_data),
        "sensor_columns_analyzed": usable_columns,
        "sensor_count": len(usable_columns),
        "strong_correlation_threshold": strong_correlation_threshold,
        "pearson_correlation_matrix": matrix_to_dict(pearson_matrix),
        "spearman_correlation_matrix": matrix_to_dict(spearman_matrix),
        "total_correlation_pairs": len(correlation_pairs),
        "strong_correlations": strong_correlations,
        "ranked_correlation_pairs": correlation_pairs,
    }

    # Save the report as JSON.
    with destination.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    return report
