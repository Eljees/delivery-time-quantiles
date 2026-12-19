"""Synthetic delivery data generator.

The generator exists so the quickstart, tests, and benchmarks run offline
with no external dataset. Synthetic results demonstrate the toolkit; they
are not evidence about any real delivery network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import haversine_km

_CITY_CENTERS = {
    "city_a": (40.7128, -74.0060),
    "city_b": (41.8781, -87.6298),
    "city_c": (29.7604, -95.3698),
}
_CITY_SPEED_FACTOR = {"city_a": 0.82, "city_b": 0.95, "city_c": 1.08}


def generate_synthetic(
    n: int = 4000,
    seed: int = 42,
    cities: tuple[str, ...] = ("city_a", "city_b", "city_c"),
    start: str = "2026-01-05",
    days: int = 28,
) -> pd.DataFrame:
    """Generate ``n`` synthetic deliveries with a known, learnable signal.

    Delivery time = driving time (distance / speed, speed varies by city
    and rush hour) + service time (items, weight, volume) + zone-density
    delay, multiplied by log-normal noise.
    """
    rng = np.random.default_rng(seed)
    city = rng.choice(list(cities), size=n)
    centers = np.array([_CITY_CENTERS[c] for c in city])
    pickup_lat = centers[:, 0] + rng.normal(0, 0.03, n)
    pickup_lon = centers[:, 1] + rng.normal(0, 0.03, n)
    dropoff_lat = centers[:, 0] + rng.normal(0, 0.07, n)
    dropoff_lon = centers[:, 1] + rng.normal(0, 0.07, n)
    distance_km = haversine_km(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)

    minutes_offset = rng.integers(0, days * 24 * 60, n)
    pickup_time = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(
        minutes_offset, unit="m"
    )
    hour = pickup_time.hour.to_numpy()
    rush = ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19))
    weekend = pickup_time.dayofweek.to_numpy() >= 5

    zone_id = rng.integers(0, 24, n)
    zone_density = rng.gamma(shape=2.0, scale=6.0, size=n) + 8.0 * rush
    items = rng.integers(1, 9, n)
    weight = np.round(rng.gamma(shape=2.0, scale=1.6, size=n), 2)
    volume = np.round(weight * rng.uniform(1.5, 4.0, n), 2)

    city_factor = np.array([_CITY_SPEED_FACTOR[c] for c in city])
    speed_kmh = 34.0 * city_factor * np.where(rush, 0.58, 1.0)
    speed_kmh *= np.where(weekend, 1.12, 1.0)
    drive_minutes = distance_km / speed_kmh * 60.0
    service_minutes = 2.0 + 0.55 * items + 0.28 * weight + 0.05 * volume
    density_delay = 0.06 * zone_density
    base = drive_minutes + service_minutes + density_delay
    delivery_minutes = np.round(base * rng.lognormal(mean=0.0, sigma=0.22, size=n), 2)

    return pd.DataFrame(
        {
            "order_id": [f"syn-{i:06d}" for i in range(n)],
            "city": city,
            "pickup_lat": pickup_lat,
            "pickup_lon": pickup_lon,
            "dropoff_lat": dropoff_lat,
            "dropoff_lon": dropoff_lon,
            "pickup_time": pickup_time,
            "package_weight_kg": weight,
            "package_volume_l": volume,
            "items_count": items,
            "zone_id": zone_id,
            "zone_density": np.round(zone_density, 2),
            "delivery_minutes": delivery_minutes,
        }
    )
