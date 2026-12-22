"""Chunk-based descriptive analysis of industrial sensor measurements."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def generate_sensor_summary(
    input_path: str | Path,
    output_path: str | Path,
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Generate full-dataset descriptive statistics without loading it all."""

    source = Path(input_path)
    destination = Path(output_path)

    if not source.is_file():
        raise FileNotFoundError(f"Dataset not found: {source}")

    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero")

    count = None
    total = None
    total_sq = None
    minimum = None
    maximum = None
    zeros = None
    ones = None
    total_rows = 0

    for chunk in pd.read_csv(source, chunksize=chunksize):
        total_rows += len(chunk)
        numeric = chunk.select_dtypes(include="number")

        if numeric.empty:
            continue

        chunk_count = numeric.count()
        chunk_sum = numeric.sum()
        chunk_sq = numeric.pow(2).sum()
        chunk_min = numeric.min()
        chunk_max = numeric.max()
        chunk_zeros = numeric.eq(0).sum()
        chunk_ones = numeric.eq(1).sum()

        if count is None:
            count = chunk_count
            total = chunk_sum
            total_sq = chunk_sq
            minimum = chunk_min
            maximum = chunk_max
            zeros = chunk_zeros
            ones = chunk_ones
        else:
            assert total is not None
            assert total_sq is not None
            assert minimum is not None
            assert maximum is not None
            assert zeros is not None
            assert ones is not None

            count = count.add(chunk_count, fill_value=0)
            total = total.add(chunk_sum, fill_value=0)
            total_sq = total_sq.add(chunk_sq, fill_value=0)

            minimum = pd.concat([minimum, chunk_min], axis=1).min(axis=1)

            maximum = pd.concat([maximum, chunk_max], axis=1).max(axis=1)

            zeros = zeros.add(chunk_zeros, fill_value=0)
            ones = ones.add(chunk_ones, fill_value=0)

    if count is None:
        raise ValueError("No numeric columns found in the dataset")

    assert total is not None
    assert total_sq is not None
    assert minimum is not None
    assert maximum is not None
    assert zeros is not None
    assert ones is not None

    mean = total / count

    denominator = count.astype("float64") - 1.0
    denominator = denominator.mask(denominator == 0)

    variance = (total_sq - (total.pow(2) / count)) / denominator
    std = np.sqrt(variance.clip(lower=0))

    summary = {}

    for column in count.index:
        is_binary = count[column] == zeros[column] + ones[column]

        summary[column] = {
            "count": int(count[column]),
            "minimum": float(minimum[column]),
            "maximum": float(maximum[column]),
            "mean": float(mean[column]),
            "standard_deviation": (
                None if pd.isna(std[column]) else float(std[column])
            ),
            "zero_count": int(zeros[column]),
            "one_count": int(ones[column]),
            "is_binary": bool(is_binary),
        }

    report = {
        "dataset": str(source),
        "total_rows": total_rows,
        "numeric_columns": len(summary),
        "statistics": summary,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report
