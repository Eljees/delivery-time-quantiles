"""Feature engineering for delivery-time prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import require_valid


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometres (scalar or array inputs)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class FeatureBuilder:
    """Fit/transform feature builder.

    Zone density is learned from the training frame (orders per zone-hour)
    unless the input already carries a ``zone_density`` column. City is
    one-hot encoded against the categories seen in training; unseen cities
    map to all-zero indicators, which is what makes cross-city evaluation
    meaningful.
    """

    def __init__(self) -> None:
        self.cities_: list[str] = []
        self.zone_density_: dict[tuple, float] = {}
        self.global_density_: float = 0.0
        self.feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        df = require_valid(df)
        self.cities_ = sorted(df["city"].astype(str).unique())
        hour = df["pickup_time"].dt.hour
        counts = df.groupby([df["city"].astype(str), df["zone_id"], hour]).size()
        self.zone_density_ = {key: float(v) for key, v in counts.items()}
        self.global_density_ = float(counts.mean()) if len(counts) else 0.0
        self.feature_names_ = list(self.transform(df).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = require_valid(df)
        hour = df["pickup_time"].dt.hour.to_numpy(dtype=float)
        dow = df["pickup_time"].dt.dayofweek.to_numpy(dtype=float)
        distance = haversine_km(
            df["pickup_lat"], df["pickup_lon"], df["dropoff_lat"], df["dropoff_lon"]
        )
        if "zone_density" in df.columns:
            density = df["zone_density"].to_numpy(dtype=float)
        else:
            keys = zip(df["city"].astype(str), df["zone_id"], hour.astype(int))
            density = np.array(
                [self.zone_density_.get(k, self.global_density_) for k in keys],
                dtype=float,
            )
        features = pd.DataFrame(
            {
                "distance_km": np.asarray(distance, dtype=float),
                "log_distance_km": np.log1p(np.asarray(distance, dtype=float)),
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "is_rush_hour": (((hour >= 7) & (hour <= 9))
                                 | ((hour >= 16) & (hour <= 19))).astype(float),
                "is_weekend": (dow >= 5).astype(float),
                "package_weight_kg": df["package_weight_kg"].to_numpy(dtype=float),
                "package_volume_l": df["package_volume_l"].to_numpy(dtype=float),
                "items_count": df["items_count"].to_numpy(dtype=float),
                "load_kg_per_item": (
                    df["package_weight_kg"].to_numpy(dtype=float)
                    / df["items_count"].to_numpy(dtype=float)
                ),
                "zone_density": density,
                "zone_id": df["zone_id"].to_numpy(dtype=float),
            },
            index=df.index,
        )
        for city in self.cities_:
            features[f"city_{city}"] = (df["city"].astype(str) == city).astype(float)
        return features

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
