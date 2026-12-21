"""Calibration-set size curve: how much local data fixes coverage?

Synthetic (offline, default; results must be labelled synthetic):

    python benchmarks/calibration_curve.py --source synthetic

LaDe (download the delivery CSVs first, see docs/benchmark.md):

    python benchmarks/calibration_curve.py --source lade \
        --lade-csv delivery_jl.csv --lade-csv delivery_yt.csv \
        --max-per-city 20000

For each seed, one model is fitted and held fixed while the conformal
adjustment is recomputed on 0 to 10,000 local calibration rows, in a
chronological setting (pooled cities, uncalibrated at size 0) and a
cross-city setting per held-out city (source-city calibration at size
0, local recalibration after that). Writes calibration_curve.csv (one
row per seed) and calibration_curve_mean_std.csv to the output
directory, and prints the mean table. See
``delivery_time_quantiles.run_calibration_curve`` for the exact splits
and the exchangeability assumption behind the random subsamples.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from conformal_benchmark import load_lade
from delivery_time_quantiles.benchmark import run_calibration_curve, summarise
from delivery_time_quantiles.synthetic import generate_synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "lade"], default="synthetic")
    parser.add_argument("--lade-csv", action="append", default=[])
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--sizes", default="0,50,100,250,500,1000,2500,5000,10000")
    parser.add_argument("--n", type=int, default=40000, help="synthetic rows")
    parser.add_argument(
        "--max-per-city", type=int, default=30000,
        help="cap rows per LaDe city (0 means no cap)",
    )
    parser.add_argument("--out", default="benchmarks/results")
    args = parser.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "lade":
        if not args.lade_csv:
            parser.error("--source lade needs at least one --lade-csv")
        df = load_lade(args.lade_csv, args.max_per_city, seed=seeds[0])
        label = "LaDe public data"
    else:
        # One fixed synthetic frame; seeds drive the model and the
        # calibration subsamples. Synthetic results say nothing about
        # any real delivery network.
        df = generate_synthetic(n=args.n, seed=1000)
        label = f"synthetic data (n={args.n})"

    curve = run_calibration_curve(df, seeds=seeds, sizes=sizes)
    table = summarise(curve, ["setting", "target", "calibration_n"])
    curve.to_csv(out_dir / "calibration_curve.csv", index=False)
    table.to_csv(out_dir / "calibration_curve_mean_std.csv", index=False)
    print(f"\nCalibration curve on {label}, seeds {seeds}")
    columns = [
        "setting", "target", "calibration_n", "seeds",
        "interval_coverage_mean", "interval_coverage_std",
        "mean_interval_width_minutes_mean", "mae_minutes_mean",
        "conformal_adjustment_minutes_mean",
    ]
    print(table[columns].round(3).to_string(index=False))
    print(f"\nwrote CSVs to {out_dir}")


if __name__ == "__main__":
    main()
