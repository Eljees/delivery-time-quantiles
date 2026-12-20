"""Loaders and adapters for public delivery datasets.

Adapters map public schemas onto the toolkit schema. They never bundle
data: download datasets from their official sources and respect their
licences. Supported shapes:

- Toolkit CSV (the schema in ``schema.py``).
- Amazon Last Mile Routing Challenge style ``route_data.json`` records
  (station / stops with lat/lng and departure times). Service time per
  stop is used as the target proxy when present.
- LaDe style parcel CSVs (``accept_time``/``delivery_time`` style columns
  with pickup/delivery coordinates). Column names vary by release, so the
  mapping below covers the documented variants and raises a clear error
  otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .schema import require_valid


def load_csv(path: str | Path, require_target: bool = False) -> pd.DataFrame:
    return require_valid(pd.read_csv(path), require_target=require_target)


def from_amazon_lastmile(route_data: dict) -> pd.DataFrame:
    """Convert Amazon Last Mile style route records to the toolkit schema.

    ``route_data`` maps route ids to records with ``station_code``,
    ``date_YYYY_MM_DD``, ``departure_time_utc`` and ``stops`` (each stop
    has ``lat``, ``lng``, ``type`` and optionally ``service_time_seconds``).
    The station stop is the pickup point for every other stop on the route.
    """
    rows = []
    for route_id, route in route_data.items():
        stops = route.get("stops", {})
        station = next(
            (s for s in stops.values() if s.get("type") == "Station"), None
        )
        if station is None:
            continue
        departure = route.get("departure_time_utc") or route.get("date_YYYY_MM_DD")
        for stop_id, stop in stops.items():
            if stop.get("type") == "Station":
                continue
            row = {
                "order_id": f"{route_id}-{stop_id}",
                "city": str(route.get("station_code", "unknown")),
                "pickup_lat": station["lat"],
                "pickup_lon": station["lng"],
                "dropoff_lat": stop["lat"],
                "dropoff_lon": stop["lng"],
                "pickup_time": departure,
                "package_weight_kg": 1.0,
                "package_volume_l": 1.0,
                "items_count": 1,
                "zone_id": stop.get("zone_id", "unknown"),
            }
            if stop.get("service_time_seconds") is not None:
                row["delivery_minutes"] = stop["service_time_seconds"] / 60.0
            rows.append(row)
    if not rows:
        raise ValueError("no delivery stops found in route_data")
    return require_valid(pd.DataFrame(rows))


def load_amazon_lastmile(path: str | Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as fh:
        return from_amazon_lastmile(json.load(fh))


# Column variants seen across LaDe releases. The published LaDe-D CSVs
# (for example delivery_jl.csv) use accept_gps_lat/lng for the courier
# position when the task was accepted, bare lat/lng for the package stop,
# aoi_id for the zone, and yearless "MM-DD HH:MM:SS" timestamps.
_LADE_COLUMN_MAP = {
    "order_id": ["order_id", "package_id", "waybill_id"],
    "city": ["city", "region_id", "city_id"],
    "pickup_lat": ["pickup_lat", "accept_gps_lat", "accept_lat", "sender_lat"],
    "pickup_lon": [
        "pickup_lon", "accept_gps_lng", "accept_lng", "sender_lng", "accept_lon",
    ],
    "dropoff_lat": ["dropoff_lat", "delivery_lat", "recipient_lat", "lat"],
    "dropoff_lon": [
        "dropoff_lon", "delivery_lng", "recipient_lng", "delivery_lon", "lng",
    ],
    "pickup_time": ["accept_time", "pickup_time", "pickup_timestamp"],
    "zone_id": ["zone_id", "aoi_id", "area_id"],
}


def _parse_lade_times(values: pd.Series, placeholder_year: int) -> pd.Series:
    """Parse LaDe timestamps, which may omit the year ("MM-DD HH:MM:SS").

    Yearless values get ``placeholder_year`` so month, day, and time of
    day survive; the year itself, and therefore day-of-week features
    derived from it, are placeholders and must not be read as the true
    collection calendar.
    """
    text = values.astype(str)
    yearless = text.str.match(r"^\d{2}-\d{2}[ T]")
    if yearless.any():
        text = text.where(~yearless, f"{placeholder_year}-" + text)
    return pd.to_datetime(text, utc=True, errors="coerce")


def from_lade(
    df: pd.DataFrame,
    placeholder_year: int = 2022,
    drop_incomplete: bool = False,
) -> pd.DataFrame:
    """Map a LaDe style parcel frame onto the toolkit schema.

    The target is accept-to-delivery minutes (``delivery_time`` minus
    ``accept_time``): how long a task took from courier acceptance to
    completion, which includes waiting and other stops on the way. It is
    not pure driving time. Rows whose delivery precedes acceptance are
    treated as next-day completions. With ``drop_incomplete=True``, rows
    missing coordinates or timestamps are dropped instead of raising;
    count them before calling if the drop rate matters to your analysis.
    """
    rename = {}
    for target, candidates in _LADE_COLUMN_MAP.items():
        found = next((c for c in candidates if c in df.columns), None)
        if found is None and target not in ("zone_id",):
            raise ValueError(
                f"LaDe frame is missing a column for {target!r}; "
                f"looked for {candidates}"
            )
        if found is not None:
            rename[found] = target
    out = df.rename(columns=rename).copy()
    if "zone_id" not in out.columns:
        out["zone_id"] = "unknown"
    out["package_weight_kg"] = out.get("package_weight_kg", 1.0)
    out["package_volume_l"] = out.get("package_volume_l", 1.0)
    out["items_count"] = out.get("items_count", 1)
    start = _parse_lade_times(out["pickup_time"], placeholder_year)
    out["pickup_time"] = start
    if "delivery_time" in df.columns and "delivery_minutes" not in out.columns:
        end = _parse_lade_times(df["delivery_time"], placeholder_year)
        minutes = (end - start).dt.total_seconds() / 60.0
        out["delivery_minutes"] = minutes.where(minutes >= 0, minutes + 24 * 60)
    if drop_incomplete:
        needed = [
            "pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon",
            "pickup_time",
        ]
        if "delivery_minutes" in out.columns:
            needed.append("delivery_minutes")
        out = out.dropna(subset=needed).reset_index(drop=True)
    return require_valid(out)


def load_lade_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    return from_lade(pd.read_csv(path), **kwargs)
