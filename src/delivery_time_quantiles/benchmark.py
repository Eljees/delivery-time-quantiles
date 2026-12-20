"""Reproducible conformal benchmark harness.

Compares three methods on identical splits, over several seeds:

- ``constant_quantile``: train-set quantiles for every row (no features).
- ``quantile_uncalibrated``: gradient-boosted quantile regression.
- ``quantile_conformal``: the same models with split-conformal
  calibration of the outer interval.

Splits are chronological (train on the past, test on the future) and
cross-city (train on other cities, test on a held-out city). A separate
coverage-width curve refits the conformal model at several nominal
interval levels on the chronological split. Every number returned here
comes from the frame passed in; label synthetic input as synthetic
wherever the results are reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import (
    coverage_width_curve,
    cross_city_split,
    evaluate,
    evaluate_by_segment,
    time_split,
)
from .models import QuantileDeliveryModel
from .schema import TARGET_COLUMN

METHODS = ("constant_quantile", "quantile_uncalibrated", "quantile_conformal")
DEFAULT_QUANTILES = (0.1, 0.5, 0.9)
DEFAULT_LEVELS = (0.5, 0.8, 0.9)


def constant_quantile_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Predict the train-set quantiles for every test row."""
    values = np.quantile(
        train[TARGET_COLUMN].to_numpy(dtype=float), list(quantiles)
    )
    columns = [f"p{int(round(q * 100))}" for q in quantiles]
    return pd.DataFrame(
        np.tile(values, (len(test), 1)), columns=columns, index=test.index
    )


def _score_split(
    split: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    quantiles: tuple[float, ...],
) -> tuple[list[dict], pd.DataFrame]:
    rows = []
    conformal_predictions = None
    nominal = quantiles[-1] - quantiles[0]
    for method in METHODS:
        if method == "constant_quantile":
            predictions = constant_quantile_predictions(train, test, quantiles)
            adjustment = 0.0
        else:
            model = QuantileDeliveryModel(
                quantiles=quantiles,
                random_state=seed,
                calibrate=method == "quantile_conformal",
            ).fit(train)
            predictions = model.predict(test)
            adjustment = model.conformal_adjustment_
            if method == "quantile_conformal":
                conformal_predictions = predictions
        metrics = evaluate(test, predictions)
        metrics.update(
            split=split,
            method=method,
            seed=seed,
            n_train=len(train),
            nominal_coverage=nominal,
            coverage_gap=metrics["interval_coverage"] - nominal,
            conformal_adjustment_minutes=adjustment,
        )
        rows.append(metrics)
    return rows, conformal_predictions


def run_benchmark(
    df: pd.DataFrame,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    test_fraction: float = 0.25,
) -> dict[str, pd.DataFrame]:
    """Run the benchmark; returns summary, levels, and segments frames.

    ``summary`` has one row per split, method, and seed. ``levels`` is
    the coverage-width curve of the conformal model on the chronological
    split, one row per nominal level and seed. ``segments`` breaks the
    chronological conformal results down by city and rush hour. Seeds
    drive the calibration split and model randomness. To include data
    randomness, generate a fresh frame per seed and call this once per
    frame with a single seed, as the benchmark script does for
    synthetic data.
    """
    summary_rows: list[dict] = []
    level_rows: list[dict] = []
    segment_rows: list[dict] = []
    cities = sorted(df["city"].astype(str).unique())

    for seed in seeds:
        train, test = time_split(df, test_fraction=test_fraction)
        rows, conformal_predictions = _score_split(
            "chronological", train, test, seed, quantiles
        )
        summary_rows.extend(rows)

        intervals = {}
        for level in levels:
            tail = (1.0 - level) / 2.0
            level_quantiles = (tail, 0.5, 1.0 - tail)
            if level_quantiles == tuple(quantiles):
                predictions = conformal_predictions
            else:
                predictions = QuantileDeliveryModel(
                    quantiles=level_quantiles, random_state=seed
                ).fit(train).predict(test)
            columns = list(predictions.columns)
            intervals[level] = (
                predictions[columns[0]].to_numpy(dtype=float),
                predictions[columns[-1]].to_numpy(dtype=float),
            )
        curve = coverage_width_curve(
            test[TARGET_COLUMN].to_numpy(dtype=float), intervals
        )
        curve["seed"] = seed
        curve["coverage_gap"] = curve["coverage"] - curve["nominal_coverage"]
        level_rows.append(curve)

        labelled = test.copy()
        hour = pd.to_datetime(labelled["pickup_time"], utc=True).dt.hour
        labelled["rush_hour"] = np.where(
            ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19)),
            "rush",
            "off_peak",
        )
        for segment in ("city", "rush_hour"):
            by_segment = evaluate_by_segment(
                labelled, conformal_predictions, segment
            ).reset_index()
            by_segment["segment"] = segment
            by_segment = by_segment.rename(columns={segment: "segment_value"})
            by_segment["seed"] = seed
            segment_rows.append(by_segment)

        if len(cities) > 1:
            for city in cities:
                city_train, city_test = cross_city_split(df, city)
                rows, _ = _score_split(
                    f"cross_city:{city}", city_train, city_test, seed, quantiles
                )
                summary_rows.extend(rows)

    return {
        "summary": pd.DataFrame(summary_rows),
        "levels": pd.concat(level_rows, ignore_index=True),
        "segments": pd.concat(segment_rows, ignore_index=True),
    }


def summarise(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Mean and standard deviation across seeds for the metric columns."""
    metric_columns = [
        column
        for column in frame.columns
        if column not in group_columns + ["seed", "n", "n_train"]
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    grouped = frame.groupby(group_columns)[metric_columns]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).add_suffix("_std")
    counts = frame.groupby(group_columns).size().rename("seeds")
    return pd.concat([counts, mean, std], axis=1).reset_index()
