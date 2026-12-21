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
DEFAULT_CALIBRATION_SIZES = (0, 50, 100, 250, 500, 1000, 2500, 5000, 10000)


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


def _curve_rows(
    setting: str,
    target: str,
    train: pd.DataFrame,
    pool: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    sizes: tuple[int, ...],
    quantiles: tuple[float, ...],
    calibrate_on_train: bool,
) -> list[dict]:
    """Coverage and width as the local calibration set grows.

    One model is fitted per seed and held fixed across sizes, so the
    curve isolates the calibration set size. Calibration rows are a
    seeded random subsample of ``pool`` (nested across sizes: larger
    sizes extend smaller ones), never drawn from ``test``. Size 0 keeps
    whatever adjustment fitting produced: source-city calibration for
    the cross-city setting, no calibration for the chronological one.
    """
    model = QuantileDeliveryModel(
        quantiles=quantiles, random_state=seed, calibrate=calibrate_on_train
    ).fit(train)
    rng = np.random.default_rng(10000 + seed)
    order = rng.permutation(len(pool))
    nominal = quantiles[-1] - quantiles[0]
    rows = []
    for size in sizes:
        if size > 0:
            if size > len(pool):
                raise ValueError(
                    f"calibration size {size} exceeds pool of {len(pool)} rows"
                )
            model.calibrate_on(pool.iloc[order[:size]])
        predictions = model.predict(test)
        metrics = evaluate(test, predictions)
        rows.append(
            {
                "setting": setting,
                "target": target,
                "seed": seed,
                "calibration_n": size,
                "n_train": len(train),
                "n_pool": len(pool),
                "n_test": len(test),
                "nominal_coverage": nominal,
                "interval_coverage": metrics["interval_coverage"],
                "coverage_gap": metrics["interval_coverage"] - nominal,
                "mean_interval_width_minutes": metrics[
                    "mean_interval_width_minutes"
                ],
                "mae_minutes": metrics["mae_minutes"],
                "conformal_adjustment_minutes": model.conformal_adjustment_,
            }
        )
    return rows


def run_calibration_curve(
    df: pd.DataFrame,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    sizes: tuple[int, ...] = DEFAULT_CALIBRATION_SIZES,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """How much calibration data does honest coverage need?

    Two settings, one row per setting, target, seed, and size:

    - ``chronological``: all cities pooled, sorted by pickup time.
      The model trains on the earliest 50% of rows with no conformal
      calibration, the calibration pool is the next 25%, and the test
      set is the latest 25%. Size 0 is the uncalibrated interval.
    - ``cross_city``: one row set per held-out city. The model trains
      and calibrates on the other cities, exactly as in
      ``run_benchmark``. The target city is sorted by pickup time; its
      earliest 75% form the local calibration pool and its latest 25%
      are the test set, so local calibration rows always precede the
      test rows. Size 0 is source-city calibration with no local data;
      larger sizes recalibrate on that many local rows without
      refitting, which is the launch question for a new city.

    Calibration subsamples are random draws from the pool, so the
    curve measures sample size, not recency: it assumes local
    calibration rows are exchangeable with the test period. Temporal
    drift inside the target city is covered by the chronological
    setting and by ``run_benchmark``, not by this curve. MAE does not
    move with calibration size because the median prediction is
    untouched; it is reported so width can be read against accuracy.
    """
    if 0 not in sizes:
        raise ValueError("sizes must include 0 (no local calibration)")
    ordered = df.sort_values("pickup_time").reset_index(drop=True)
    n = len(ordered)
    chrono_train = ordered.iloc[: n // 2]
    chrono_pool = ordered.iloc[n // 2 : 3 * n // 4]
    chrono_test = ordered.iloc[3 * n // 4 :]
    cities = sorted(df["city"].astype(str).unique())

    rows: list[dict] = []
    for seed in seeds:
        rows.extend(
            _curve_rows(
                "chronological", "pooled", chrono_train, chrono_pool,
                chrono_test, seed, sizes, quantiles,
                calibrate_on_train=False,
            )
        )
        if len(cities) > 1:
            for city in cities:
                source = df[df["city"].astype(str) != city]
                target = (
                    df[df["city"].astype(str) == city]
                    .sort_values("pickup_time")
                    .reset_index(drop=True)
                )
                cut = 3 * len(target) // 4
                rows.extend(
                    _curve_rows(
                        "cross_city", city, source, target.iloc[:cut],
                        target.iloc[cut:], seed, sizes, quantiles,
                        calibrate_on_train=True,
                    )
                )
    return pd.DataFrame(rows)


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
