"""Quantile regression models with conformal interval calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FeatureBuilder
from .schema import TARGET_COLUMN, require_valid


class QuantileDeliveryModel:
    """Gradient-boosted quantile regressors for delivery minutes.

    Fits one ``HistGradientBoostingRegressor`` per requested quantile, then
    calibrates the outer interval on a held-out calibration slice with a
    split-conformal adjustment so empirical coverage matches the nominal
    level on data drawn from the same distribution. Quantile crossing is
    removed by sorting each prediction row. Set ``calibrate=False`` for
    the uncalibrated quantile-regression baseline.
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        calibration_fraction: float = 0.2,
        random_state: int = 42,
        calibrate: bool = True,
        **model_kwargs,
    ) -> None:
        if not 0 < calibration_fraction < 0.9:
            raise ValueError("calibration_fraction must be in (0, 0.9)")
        self.quantiles = tuple(sorted(quantiles))
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state
        self.calibrate = calibrate
        self.model_kwargs = {
            "max_iter": 200,
            "learning_rate": 0.08,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            **model_kwargs,
        }
        self.features_ = FeatureBuilder()
        self.models_: dict[float, HistGradientBoostingRegressor] = {}
        self.conformal_adjustment_: float = 0.0

    def fit(self, df: pd.DataFrame) -> "QuantileDeliveryModel":
        df = require_valid(df, require_target=True)
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(len(df))
        n_cal = max(50, int(len(df) * self.calibration_fraction))
        cal_idx, train_idx = order[:n_cal], order[n_cal:]
        train, cal = df.iloc[train_idx], df.iloc[cal_idx]

        x_train = self.features_.fit_transform(train)
        y_train = train[TARGET_COLUMN].to_numpy(dtype=float)
        for q in self.quantiles:
            model = HistGradientBoostingRegressor(
                loss="quantile", quantile=q,
                random_state=self.random_state, **self.model_kwargs,
            )
            model.fit(x_train, y_train)
            self.models_[q] = model

        if not self.calibrate:
            # Uncalibrated baseline: same quantile models, no conformal
            # adjustment. Useful for measuring what calibration buys.
            self.conformal_adjustment_ = 0.0
            return self
        self.calibrate_on(cal)
        return self

    def calibrate_on(self, df: pd.DataFrame) -> float:
        """Recompute the conformal adjustment on labelled local data.

        The quantile models are not refitted; only the constant
        split-conformal adjustment of the outer interval changes. This
        is the local-recalibration step for a new city: keep the model
        trained elsewhere, collect a modest number of local outcomes,
        and reset the adjustment so coverage matches the nominal level
        under the local distribution. It cannot repair a model whose
        predictions rank or scale badly in the new city; that shows up
        as a much wider interval, which is the honest signal to
        retrain. Returns the new adjustment in minutes.
        """
        if not self.models_:
            raise RuntimeError("model is not fitted")
        df = require_valid(df, require_target=True)
        raw = self._raw_predict(df)
        low, high = raw[:, 0], raw[:, -1]
        y = df[TARGET_COLUMN].to_numpy(dtype=float)
        scores = np.maximum(low - y, y - high)
        nominal = self.quantiles[-1] - self.quantiles[0]
        level = min(1.0, np.ceil((len(scores) + 1) * nominal) / len(scores))
        self.conformal_adjustment_ = float(np.quantile(scores, level))
        return self.conformal_adjustment_

    def _raw_predict(self, df: pd.DataFrame) -> np.ndarray:
        x = self.features_.transform(df)
        preds = np.column_stack(
            [self.models_[q].predict(x) for q in self.quantiles]
        )
        return np.sort(np.clip(preds, 0.1, None), axis=1)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with one ``pXX`` column per quantile."""
        if not self.models_:
            raise RuntimeError("model is not fitted")
        preds = self._raw_predict(df)
        preds[:, 0] = np.clip(preds[:, 0] - self.conformal_adjustment_, 0.1, None)
        preds[:, -1] = preds[:, -1] + self.conformal_adjustment_
        preds = np.sort(preds, axis=1)
        columns = [f"p{int(round(q * 100))}" for q in self.quantiles]
        return pd.DataFrame(preds, columns=columns, index=df.index)
