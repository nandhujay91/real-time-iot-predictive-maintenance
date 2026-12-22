"""Unit tests for sensor relationship analysis."""

import json

import pandas as pd
import pytest

from analysis.sensor_relationship_analysis import (
    SENSOR_PAIRS,
    generate_sensor_relationship_report,
)


@pytest.fixture
def sensor_dataset(tmp_path):
    """Create a synthetic sensor dataset for testing."""
    size = 100
    values = list(range(size))

    data = pd.DataFrame(
        {
            "TP3": values,
            "Reservoirs": [value * 2 for value in values],
            "COMP": [value % 2 for value in values],
            "MPG": [value % 2 for value in values],
            "DV_eletric": [1 - value % 2 for value in values],
            "TP2": values,
            "H1": [-value for value in values],
        }
    )

    input_path = tmp_path / "sensor_data.csv"
    data.to_csv(input_path, index=False)

    return input_path


@pytest.fixture
def output_paths(tmp_path):
    """Provide report and plot output paths."""
    return (
        tmp_path / "reports" / "sensor_relationship_report.json",
        tmp_path / "reports" / "plots",
    )


def test_expected_sensor_pairs():
    """Verify that all five required sensor pairs are configured."""
    assert len(SENSOR_PAIRS) == 5

    assert ("TP3", "Reservoirs") in SENSOR_PAIRS
    assert ("COMP", "MPG") in SENSOR_PAIRS
    assert ("COMP", "DV_eletric") in SENSOR_PAIRS
    assert ("TP2", "H1") in SENSOR_PAIRS
    assert ("H1", "COMP") in SENSOR_PAIRS


def test_generate_sensor_relationship_report(
    sensor_dataset,
    output_paths,
):
    """Verify successful report generation."""
    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        input_path=sensor_dataset,
        output_path=report_path,
        plot_directory=plot_directory,
    )

    assert report["relationships_analysed"] == 5
    assert report["total_records"] == 100
    assert len(report["relationships"]) == 5

    assert report_path.exists()
    assert plot_directory.exists()


def test_report_contains_pearson_and_spearman(
    sensor_dataset,
    output_paths,
):
    """Verify correlation statistics are included."""
    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
    )

    for relationship in report["relationships"]:
        assert "pearson_correlation" in relationship
        assert "spearman_correlation" in relationship
        assert "pearson_p_value" in relationship
        assert "spearman_p_value" in relationship


def test_perfect_positive_relationship(
    sensor_dataset,
    output_paths,
):
    """Verify perfect positive correlation detection."""
    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
    )

    relationship = report["relationships"][0]

    assert relationship["sensor_x"] == "TP3"
    assert relationship["sensor_y"] == "Reservoirs"
    assert relationship["pearson_correlation"] == pytest.approx(1.0)
    assert relationship["spearman_correlation"] == pytest.approx(1.0)


def test_perfect_negative_relationship(
    sensor_dataset,
    output_paths,
):
    """Verify perfect negative correlation detection."""
    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
    )

    relationship = report["relationships"][3]

    assert relationship["pearson_correlation"] == pytest.approx(-1.0)
    assert relationship["spearman_correlation"] == pytest.approx(-1.0)


def test_scatter_plots_are_generated(
    sensor_dataset,
    output_paths,
):
    """Verify that five scatter plot images are generated."""
    report_path, plot_directory = output_paths

    generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
    )

    plots = list(plot_directory.glob("*.png"))

    assert len(plots) == 5


def test_json_report_is_valid(
    sensor_dataset,
    output_paths,
):
    """Verify that the generated JSON report can be read."""
    report_path, plot_directory = output_paths

    generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
    )

    with report_path.open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["relationships_analysed"] == 5


def test_missing_input_file(tmp_path, output_paths):
    """Verify missing input file handling."""
    report_path, plot_directory = output_paths

    with pytest.raises(FileNotFoundError):
        generate_sensor_relationship_report(
            tmp_path / "missing.csv",
            report_path,
            plot_directory,
        )


def test_missing_sensor_column(tmp_path, output_paths):
    """Verify missing required sensor column handling."""
    input_path = tmp_path / "incomplete.csv"

    pd.DataFrame(
        {
            "TP3": [1, 2, 3],
            "Reservoirs": [2, 4, 6],
        }
    ).to_csv(input_path, index=False)

    report_path, plot_directory = output_paths

    with pytest.raises(ValueError, match="Missing required sensor columns"):
        generate_sensor_relationship_report(
            input_path,
            report_path,
            plot_directory,
        )


def test_empty_dataset(tmp_path, output_paths):
    """Verify empty dataset handling."""
    input_path = tmp_path / "empty.csv"

    pd.DataFrame(
        columns=[
            "TP3",
            "Reservoirs",
            "COMP",
            "MPG",
            "DV_eletric",
            "TP2",
            "H1",
        ]
    ).to_csv(input_path, index=False)

    report_path, plot_directory = output_paths

    with pytest.raises(ValueError, match="empty"):
        generate_sensor_relationship_report(
            input_path,
            report_path,
            plot_directory,
        )


def test_invalid_sample_size(sensor_dataset, output_paths):
    """Verify invalid sample size handling."""
    report_path, plot_directory = output_paths

    with pytest.raises(ValueError, match="sample_size"):
        generate_sensor_relationship_report(
            sensor_dataset,
            report_path,
            plot_directory,
            sample_size=1,
        )


def test_report_cannot_overwrite_input(sensor_dataset, tmp_path):
    """Verify input and report paths cannot be identical."""
    with pytest.raises(ValueError, match="different"):
        generate_sensor_relationship_report(
            sensor_dataset,
            sensor_dataset,
            tmp_path / "plots",
        )


def test_report_contains_sensor_distributions(
    sensor_dataset,
    output_paths,
):
    """Verify descriptive statistics are included."""
    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
    )

    relationship = report["relationships"][0]

    for key in ("mean", "std", "min", "max"):
        assert key in relationship["sensor_x_distribution"]
        assert key in relationship["sensor_y_distribution"]


def test_plot_sample_size(sensor_dataset, output_paths):
    """Verify scatter plot sampling respects the configured limit."""
    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        sensor_dataset,
        report_path,
        plot_directory,
        sample_size=20,
    )

    assert report["plot_sample_size"] == 20
    assert report["total_records"] == 100


def test_non_numeric_values_are_handled(tmp_path, output_paths):
    """Verify invalid sensor values are excluded from calculations."""
    input_path = tmp_path / "sensor_data.csv"

    data = pd.DataFrame(
        {
            "TP3": list(range(20)),
            "Reservoirs": [value * 2 for value in range(20)],
            "COMP": [value % 2 for value in range(20)],
            "MPG": [value % 2 for value in range(20)],
            "DV_eletric": [1 - value % 2 for value in range(20)],
            "TP2": list(range(20)),
            "H1": [-value for value in range(20)],
        }
    )

    # Pandas requires an object column to store both numbers and strings.
    data["TP3"] = data["TP3"].astype(object)
    data.loc[0, "TP3"] = "invalid"

    data.to_csv(input_path, index=False)

    report_path, plot_directory = output_paths

    report = generate_sensor_relationship_report(
        input_path,
        report_path,
        plot_directory,
    )

    relationship = report["relationships"][0]

    assert relationship["observations"] == 19
