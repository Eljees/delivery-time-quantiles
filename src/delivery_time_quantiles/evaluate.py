"""Evaluation metrics and honest data splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import TARGET_COLUMN


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    """Pinball (quantile) loss; lower is better, optimum at the quantile."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def coverage(y_true, lower, upper) -> float:
    """Fraction of true values inside [lower, upper]."""
    y_true = np.asarray(y_true, dtype=float)
    inside = (y_true >= np.asarray(lower, dtype=float)) & (
        y_true <= np.asarray(upper, dtype=float)
    )
    return float(np.mean(inside))


def evaluate(df: pd.DataFrame, predictions: pd.DataFrame) -> dict:
    """Score predictions (p10/p50/p90 style columns) against the target."""
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    cols = list(predictions.columns)
    median_col = "p50" if "p50" in cols else cols[len(cols) // 2]
    result = {
        "n": int(len(df)),
        "mae_minutes": float(np.mean(np.abs(y - predictions[median_col]))),
        "median_absolute_error_minutes": float(
            np.median(np.abs(y - predictions[median_col]))
        ),
        "mean_actual_minutes": float(np.mean(y)),
    }
    for col in cols:
        q = int(col[1:]) / 100
        result[f"pinball_{col}"] = pinball_loss(y, predictions[col], q)
    if len(cols) >= 2:
        result["interval_coverage"] = coverage(
            y, predictions[cols[0]], predictions[cols[-1]]
        )
        result["mean_interval_width_minutes"] = float(
            np.mean(predictions[cols[-1]] - predictions[cols[0]])
        )
    return result


def evaluate_by_segment(
    df: pd.DataFrame, predictions: pd.DataFrame, segment: str
) -> pd.DataFrame:
    """Evaluate separately per segment value (e.g. city, rush hour)."""
    rows = []
    for value, idx in df.groupby(segment).groups.items():
        metrics = evaluate(df.loc[idx], predictions.loc[idx])
        metrics[segment] = value
        rows.append(metrics)
    return pd.DataFrame(rows).set_index(segment)


def time_split(df: pd.DataFrame, test_fraction: float = 0.25):
    """Chronological split: train on the past, test on the future."""
    ordered = df.sort_values("pickup_time").reset_index(drop=True)
    cut = int(len(ordered) * (1 - test_fraction))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def cross_city_split(df: pd.DataFrame, test_city: str):
    """Train on every city except ``test_city``; test only on that city.

    This measures geographic generalisation: can a model trained elsewhere
    promise delivery times in a city it has never seen?
    """
    test = df[df["city"].astype(str) == test_city].copy()
    train = df[df["city"].astype(str) != test_city].copy()
    if train.empty or test.empty:
        raise ValueError(f"cross-city split for {test_city!r} produced an empty side")
    return train, test
