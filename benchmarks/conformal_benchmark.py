"""Run the conformal benchmark on synthetic data or public LaDe CSVs.

Synthetic (offline, default; results must be labelled synthetic):

    python benchmarks/conformal_benchmark.py --source synthetic

LaDe (download the delivery CSVs first, see docs/benchmark.md):

    python benchmarks/conformal_benchmark.py --source lade \
        --lade-csv delivery_jl.csv --lade-csv delivery_yt.csv

Writes summary.csv, levels.csv, and segments.csv (one row per seed)
plus mean/std tables to the output directory, and prints the tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from delivery_time_quantiles.benchmark import run_benchmark, summarise
from delivery_time_quantiles.data import from_lade
from delivery_time_quantiles.synthetic import generate_synthetic

MAX_MINUTES = 24 * 60  # drop accept-to-delivery spans over a day


def load_lade(paths: list[str], max_per_city: int, seed: int) -> pd.DataFrame:
    frames = []
    for path in paths:
        raw = pd.read_csv(path)
        before = len(raw)
        raw = raw.dropna(subset=["accept_gps_lat", "accept_gps_lng"])
        dropped_gps = before - len(raw)
        df = from_lade(raw)
        before = len(df)
        df = df[(df["delivery_minutes"] > 0) & (df["delivery_minutes"] <= MAX_MINUTES)]
        dropped_span = before - len(df)
        print(
            f"{path}: {len(df)} rows kept "
            f"({dropped_gps} missing accept GPS, "
            f"{dropped_span} zero or over-24h spans dropped)"
        )
        if max_per_city and len(df) > max_per_city:
            df = df.sample(n=max_per_city, random_state=seed)
            print(f"  sampled {max_per_city} rows (seed {seed})")
        df = df.copy()
        df["order_id"] = df["city"].astype(str) + "-" + df["order_id"].astype(str)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    print(
        f"combined: {len(combined)} rows, cities "
        f"{sorted(combined['city'].astype(str).unique())}, "
        f"pickup_time {combined['pickup_time'].min()} to "
        f"{combined['pickup_time'].max()} (placeholder year)"
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "lade"], default="synthetic")
    parser.add_argument("--lade-csv", action="append", default=[])
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--n", type=int, default=12000, help="synthetic rows per seed")
    parser.add_argument(
        "--max-per-city", type=int, default=30000,
        help="cap rows per LaDe city (0 means no cap)",
    )
    parser.add_argument("--out", default="benchmarks/results")
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "lade":
        if not args.lade_csv:
            parser.error("--source lade needs at least one --lade-csv")
        df = load_lade(args.lade_csv, args.max_per_city, seed=seeds[0])
        results = run_benchmark(df, seeds=seeds)
        label = "LaDe public data"
    else:
        # Fresh synthetic data per seed, so seed variation includes the
        # data draw, not only model randomness. Synthetic results say
        # nothing about any real delivery network.
        per_seed = []
        for seed in seeds:
            frame = generate_synthetic(n=args.n, seed=1000 + seed)
            per_seed.append(run_benchmark(frame, seeds=(seed,)))
        results = {
            key: pd.concat([r[key] for r in per_seed], ignore_index=True)
            for key in per_seed[0]
        }
        label = f"synthetic data (n={args.n} per seed)"

    print(f"\nBenchmark on {label}, seeds {seeds}")
    tables = {
        "summary": summarise(results["summary"], ["split", "method"]),
        "levels": summarise(results["levels"], ["nominal_coverage"]),
        "segments": summarise(
            results["segments"], ["segment", "segment_value"]
        ),
    }
    for name, frame in results.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}_mean_std.csv", index=False)
        print(f"\n{name} (mean across seeds):")
        print(table.round(3).to_string(index=False))
    print(f"\nwrote CSVs to {out_dir}")


if __name__ == "__main__":
    main()
