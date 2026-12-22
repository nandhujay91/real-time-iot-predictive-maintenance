"""Analyse relationships between selected industrial sensor measurements."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr

SENSOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("TP3", "Reservoirs"),
    ("COMP", "MPG"),
    ("COMP", "DV_eletric"),
    ("TP2", "H1"),
    ("H1", "COMP"),
)


def _calculate_relationship(
    data: pd.DataFrame,
    sensor_x: str,
    sensor_y: str,
) -> dict[str, Any]:
    """Calculate statistical relationships between two sensor columns."""
    pair_data = data[[sensor_x, sensor_y]].copy()

    pair_data = pair_data.apply(pd.to_numeric, errors="coerce")
    pair_data = pair_data.replace([float("inf"), float("-inf")], pd.NA)
    pair_data = pair_data.dropna()

    observations = len(pair_data)

    if observations < 2:
        raise ValueError(
            f"Insufficient valid observations for {sensor_x} and {sensor_y}."
        )

    if pair_data[sensor_x].nunique() < 2:
        raise ValueError(f"{sensor_x} has insufficient variation.")

    if pair_data[sensor_y].nunique() < 2:
        raise ValueError(f"{sensor_y} has insufficient variation.")

    pearson_result = pearsonr(
        pair_data[sensor_x],
        pair_data[sensor_y],
    )

    spearman_result = spearmanr(
        pair_data[sensor_x],
        pair_data[sensor_y],
    )

    return {
        "sensor_x": sensor_x,
        "sensor_y": sensor_y,
        "observations": observations,
        "pearson_correlation": float(pearson_result.statistic),
        "pearson_p_value": float(pearson_result.pvalue),
        "spearman_correlation": float(spearman_result.statistic),
        "spearman_p_value": float(spearman_result.pvalue),
        "sensor_x_distribution": {
            "mean": float(pair_data[sensor_x].mean()),
            "std": float(pair_data[sensor_x].std()),
            "min": float(pair_data[sensor_x].min()),
            "max": float(pair_data[sensor_x].max()),
        },
        "sensor_y_distribution": {
            "mean": float(pair_data[sensor_y].mean()),
            "std": float(pair_data[sensor_y].std()),
            "min": float(pair_data[sensor_y].min()),
            "max": float(pair_data[sensor_y].max()),
        },
    }


def _generate_scatter_plot(
    data: pd.DataFrame,
    sensor_x: str,
    sensor_y: str,
    output_directory: Path,
) -> str:
    """Generate and save a scatter plot for a sensor pair."""
    pair_data = data[[sensor_x, sensor_y]].copy()

    pair_data = pair_data.apply(pd.to_numeric, errors="coerce")
    pair_data = pair_data.replace([float("inf"), float("-inf")], pd.NA)
    pair_data = pair_data.dropna()

    figure, axis = plt.subplots(figsize=(9, 6))

    axis.scatter(
        pair_data[sensor_x],
        pair_data[sensor_y],
        alpha=0.25,
        s=8,
    )

    axis.set_title(f"{sensor_x} vs {sensor_y}")
    axis.set_xlabel(sensor_x)
    axis.set_ylabel(sensor_y)
    axis.grid(True, alpha=0.3)

    figure.tight_layout()

    filename = f"{sensor_x.lower()}_vs_{sensor_y.lower()}.png"
    output_path = output_directory / filename

    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return str(output_path)


def generate_sensor_relationship_report(
    input_path: str | Path,
    output_path: str | Path,
    plot_directory: str | Path,
    sample_size: int = 50_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Analyse selected sensor relationships and generate plots and JSON."""
    input_file = Path(input_path)
    report_file = Path(output_path)
    plots_directory = Path(plot_directory)

    if not input_file.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_file}")

    if sample_size < 2:
        raise ValueError("sample_size must be at least 2.")

    if report_file.resolve() == input_file.resolve():
        raise ValueError("Input and report paths must be different.")

    if report_file.resolve() == plots_directory.resolve():
        raise ValueError("Report path cannot be the plot directory.")

    data = pd.read_csv(input_file)

    if data.empty:
        raise ValueError("Input dataset is empty.")

    required_columns = sorted({sensor for pair in SENSOR_PAIRS for sensor in pair})

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required sensor columns: {missing_columns}")

    numeric_data = data[required_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    numeric_data = numeric_data.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    )

    numeric_data = numeric_data.dropna(how="all")

    if numeric_data.empty:
        raise ValueError("No valid numeric sensor observations found.")

    if len(numeric_data) > sample_size:
        plot_data = numeric_data.sample(
            n=sample_size,
            random_state=random_state,
        )
    else:
        plot_data = numeric_data

    plots_directory.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    relationships: list[dict[str, Any]] = []

    for sensor_x, sensor_y in SENSOR_PAIRS:
        relationship = _calculate_relationship(
            numeric_data,
            sensor_x,
            sensor_y,
        )

        plot_path = _generate_scatter_plot(
            plot_data,
            sensor_x,
            sensor_y,
            plots_directory,
        )

        relationship["scatter_plot"] = plot_path
        relationships.append(relationship)

    report: dict[str, Any] = {
        "dataset": str(input_file),
        "total_records": len(data),
        "plot_sample_size": len(plot_data),
        "relationships_analysed": len(relationships),
        "relationships": relationships,
    }

    with report_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    return report
