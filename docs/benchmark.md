# Conformal benchmark

Does split-conformal calibration make delivery-time intervals honest,
and what breaks when the city changes? This page reports a fixed
benchmark on public data, plus the same harness on synthetic data.
Every number below is reproducible with
[`benchmarks/conformal_benchmark.py`](../benchmarks/conformal_benchmark.py);
per-seed rows are written to CSV by the script.

## Methods compared

All three methods see identical splits and predict p10 / p50 / p90, so
the nominal interval coverage is 0.80.

- `constant_quantile`: the train-set p10 / p50 / p90 for every row. No
  features. This is the bar a model has to clear.
- `quantile_uncalibrated`: one `HistGradientBoostingRegressor` per
  quantile (`QuantileDeliveryModel(calibrate=False)`).
- `quantile_conformal`: the same quantile models with a split-conformal
  adjustment of the outer interval, calibrated on a held-out 20% slice
  of the training rows.

Splits: chronological (train on the earliest 75%, test on the latest
25%) and cross-city (train on one city, test on the other). Metrics:
MAE and pinball loss in minutes, empirical interval coverage against
the 0.80 nominal level, and mean interval width in minutes. Results
are mean plus or minus standard deviation over 5 seeds (seeds 0 to 4);
on LaDe the seeds drive the calibration split and model randomness,
the data draw is fixed.

## LaDe public data

Source: LaDe-D delivery CSVs for Jilin (`delivery_jl.csv`, 31,415 rows)
and Yantai (`delivery_yt.csv`, 206,431 rows), downloaded from the
official Hugging Face release at
<https://huggingface.co/datasets/Cainiao-AI/LaDe> (Apache 2.0). No data
is bundled in this repository.

Target definition: `delivery_time` minus `accept_time`, in minutes.
That is accept-to-completion time for a courier task. It includes
waiting, batching, and other stops, so it is much longer than pure
driving time (test mean 225.6 minutes on the chronological split) and
must not be read as an ETA for a single parcel drive. Features are the
toolkit defaults: accept-GPS to stop distance, time of day, zone, and
city indicators. LaDe carries no package weight or volume, so those
features are constant. Timestamps in LaDe omit the year; the adapter
inserts a placeholder year, so month, day, and time of day are real
but day-of-week features are approximate.

Cleaning, applied by the benchmark script and reported when it runs:
rows missing accept GPS are dropped (955 in Jilin, 2,422 in Yantai),
as are zero or over-24-hour spans (51 and 2,885). Each city is then
sampled to 20,000 rows with seed 0, giving 40,000 rows spanning
May 1 to October 31 by month and day.

### Results

Chronological split (30,000 train, 10,000 test, mean actual 225.6 min):

| Method | MAE (min) | Pinball p10 | Pinball p50 | Pinball p90 | Coverage (nominal 0.80) | Mean width (min) |
|---|---|---|---|---|---|---|
| constant_quantile | 119.27 | 19.00 | 59.63 | 33.12 | 0.795 | 374.0 |
| quantile_uncalibrated | 97.11 +/- 0.33 | 16.18 | 48.56 | 29.77 | 0.770 +/- 0.004 | 311.4 |
| quantile_conformal | 97.11 +/- 0.33 | 16.14 | 48.56 | 29.73 | 0.799 +/- 0.001 | 322.4 |

Cross-city splits (20,000 train, 20,000 test):

| Held-out city | Method | MAE (min) | Pinball p10 | Pinball p50 | Pinball p90 | Coverage (nominal 0.80) | Mean width (min) |
|---|---|---|---|---|---|---|---|
| Jilin (mean actual 202.0) | constant_quantile | 107.76 | 17.06 | 53.88 | 32.44 | 0.835 | 417.0 |
| Jilin | quantile_uncalibrated | 101.18 +/- 1.49 | 15.77 | 50.59 | 31.32 | 0.851 +/- 0.012 | 399.0 |
| Jilin | quantile_conformal | 101.18 +/- 1.49 | 15.86 | 50.59 | 31.55 | 0.874 +/- 0.007 | 409.8 |
| Yantai (mean actual 241.7) | constant_quantile | 131.47 | 20.54 | 65.74 | 38.41 | 0.732 | 330.0 |
| Yantai | quantile_uncalibrated | 136.31 +/- 5.09 | 19.70 | 68.16 | 35.71 | 0.702 +/- 0.017 | 336.8 |
| Yantai | quantile_conformal | 136.31 +/- 5.09 | 19.41 | 68.16 | 35.50 | 0.727 +/- 0.015 | 348.3 |

Coverage-width curve, conformal model, chronological split:

| Nominal coverage | Empirical coverage | Mean width (min) |
|---|---|---|
| 0.50 | 0.509 +/- 0.003 | 162.0 |
| 0.80 | 0.799 +/- 0.001 | 322.4 |
| 0.90 | 0.897 +/- 0.004 | 421.7 |

By segment, conformal model, chronological split:

| Segment | n | MAE (min) | Coverage | Mean width (min) | Mean actual (min) |
|---|---|---|---|---|---|
| Jilin | 4,176 | 88.43 | 0.812 | 286.6 | 209.5 |
| Yantai | 5,824 | 103.34 | 0.790 | 348.0 | 237.2 |
| Rush hour accept | 5,909 | 99.58 | 0.801 | 319.2 | 241.1 |
| Off-peak accept | 4,091 | 93.55 | 0.796 | 327.0 | 203.3 |

### Reading the results

- On future data from the same cities, calibration does its job: the
  raw quantile interval covers 0.770 against a 0.80 promise, the
  conformal interval covers 0.799, at a cost of about 11 minutes of
  extra width. The same holds at nominal 0.50 and 0.90.
- The feature model beats the constant baseline on MAE by about 22
  minutes chronologically (97.1 vs 119.3) with a narrower interval.
- Cross-city is where honesty breaks, in both directions. Trained on
  Yantai and tested on Jilin, intervals over-cover (0.874); trained on
  Jilin and tested on Yantai they under-cover (0.727) and MAE is worse
  than the constant baseline (136.3 vs 131.5). Conformal calibration
  fixes coverage under the calibration distribution; it cannot fix a
  city shift. A new city needs local calibration data before its
  intervals can be trusted, which is exactly the failure mode this
  toolkit exists to measure.
- Segment coverage stays close to nominal within the chronological
  split, with Jilin slightly over (0.812) and Yantai slightly under
  (0.790). Per-segment (Mondrian) calibration is the natural next step.

## Calibration-set size: how much local data fixes coverage?

The cross-city result above raises the launch question: if a model
trained and calibrated elsewhere arrives in a new city, how many
labelled local rows, used only to recompute the conformal adjustment
with the model held fixed (`QuantileDeliveryModel.calibrate_on`), does
it take to restore nominal coverage, and what happens to width?

Method, on the same 40,000-row LaDe sample, seeds 0 to 4, nominal
coverage 0.80. One model is fitted per seed and held fixed across
sizes, so the curve isolates calibration set size. Calibration rows
are seeded random subsamples, nested across sizes, drawn from a pool
that always precedes the test rows in time; test rows are never used
for calibration. Random subsamples measure sample size, not recency:
they assume local calibration rows are exchangeable with the test
period. Two settings:

- Chronological, pooled cities: train on the earliest 50% of rows
  with no conformal calibration, calibration pool the next 25%
  (10,000 rows), test the latest 25% (10,000 rows). Size 0 is the
  uncalibrated interval. Training on half the data makes MAE worse
  than the headline benchmark (99.93 vs 97.11 minutes); the settings
  are not directly comparable.
- Cross-city, per held-out city: train and calibrate on the other
  city, as in the benchmark above. The target city is sorted by
  accept time; its earliest 75% (15,000 rows) form the local pool and
  its latest 25% (5,000 rows) are the test set, so cross-city MAE
  here (Jilin 105.23, Yantai 132.85) is measured on a later subset
  than the full-city figures above. Size 0 is source-city calibration
  with no local data.

Coverage, mean plus or minus standard deviation over 5 seeds:

| Calibration rows | Chronological pooled | Cross-city Jilin | Cross-city Yantai |
|---|---|---|---|
| 0 | 0.769 +/- 0.005 | 0.872 +/- 0.008 | 0.736 +/- 0.017 |
| 50 | 0.864 +/- 0.017 | 0.784 +/- 0.024 | 0.835 +/- 0.041 |
| 100 | 0.824 +/- 0.038 | 0.787 +/- 0.019 | 0.834 +/- 0.024 |
| 250 | 0.816 +/- 0.029 | 0.802 +/- 0.020 | 0.814 +/- 0.007 |
| 500 | 0.808 +/- 0.015 | 0.811 +/- 0.011 | 0.812 +/- 0.004 |
| 1,000 | 0.809 +/- 0.013 | 0.810 +/- 0.009 | 0.806 +/- 0.006 |
| 2,500 | 0.807 +/- 0.007 | 0.808 +/- 0.005 | 0.809 +/- 0.007 |
| 5,000 | 0.806 +/- 0.004 | 0.807 +/- 0.003 | 0.811 +/- 0.006 |
| 10,000 | 0.807 +/- 0.002 | 0.809 +/- 0.002 | 0.813 +/- 0.004 |

Mean interval width in minutes at selected sizes:

| Calibration rows | Chronological pooled | Cross-city Jilin | Cross-city Yantai |
|---|---|---|---|
| 0 | 311.5 | 429.5 | 353.0 |
| 500 | 327.1 | 397.9 | 391.7 |
| 10,000 | 326.6 | 397.3 | 391.9 |

Reading the curve:

- Local recalibration fixes cross-city coverage in both directions
  without refitting. Jilin over-coverage (0.872) comes down to 0.809
  and the interval narrows by about 32 minutes; Yantai
  under-coverage (0.736) rises to 0.813 at a cost of about 39
  minutes of extra width. Coverage is repaired; accuracy is not.
  MAE is unchanged by construction, because calibration never touches
  the median, and the Yantai model is still the weaker model.
- A few hundred local rows get most of the way there. At 500 rows,
  coverage is within about 0.01 of nominal in all three settings.
  What larger sets buy is stability: the seed standard deviation
  falls from 0.017 to 0.041 at 50 rows to at most 0.007 at 2,500
  rows. A launch decision based on 50 local outcomes is a coin flip
  about which side of nominal it lands on.
- Small calibration sets over-cover in the chronological and Yantai
  settings (0.864 and 0.835 at 50 rows) and under-cover in Jilin
  (0.784). The finite-sample conformal correction and heavy-tailed
  calibration scores make small-sample adjustments noisy and, where
  the pool period is harder than the test period, biased wide. The
  slight over-coverage that remains at 10,000 rows (0.807 to 0.813)
  is consistent with the pool preceding the test period: calibration
  matches the pool distribution, and drift between pool and test is
  not corrected by more pool data.
- Limits: two cities, one sampled frame, random rather than most
  recent calibration rows, and a constant adjustment that cannot fix
  segment-level miscoverage inside the new city. Per-segment
  (Mondrian) local calibration is the natural next step.

Reproduce with
[`benchmarks/calibration_curve.py`](../benchmarks/calibration_curve.py);
library entry point: `delivery_time_quantiles.run_calibration_curve`.

## Synthetic data

The same harness on the built-in synthetic generator (8,000 rows per
seed, fresh data draw per seed, seeds 0 to 4). Synthetic numbers
demonstrate the harness only; they say nothing about any real delivery
network.

| Split | Method | MAE (min) | Pinball p50 | Coverage (nominal 0.80) | Mean width (min) |
|---|---|---|---|---|---|
| chronological | constant_quantile | 10.99 | 5.50 | 0.809 | 35.8 |
| chronological | quantile_uncalibrated | 5.15 | 2.57 | 0.680 | 13.2 |
| chronological | quantile_conformal | 5.15 | 2.57 | 0.792 | 16.0 |
| cross_city:city_a | quantile_conformal | 7.10 | 3.55 | 0.671 | 14.7 |
| cross_city:city_b | quantile_conformal | 5.17 | 2.59 | 0.794 | 15.3 |
| cross_city:city_c | quantile_conformal | 5.58 | 2.79 | 0.761 | 16.9 |

Synthetic coverage-width curve (chronological): nominal 0.50 covers
0.485 at 8.2 minutes mean width, nominal 0.80 covers 0.792 at 16.0
minutes, nominal 0.90 covers 0.900 at 21.0 minutes. The synthetic
generator has strong city speed differences, so held-out-city coverage
drops there too, by design.

## Reproduce

```bash
# Synthetic, offline:
python benchmarks/conformal_benchmark.py --source synthetic --n 8000

# LaDe: download delivery_jl.csv and delivery_yt.csv from
# https://huggingface.co/datasets/Cainiao-AI/LaDe/tree/main/delivery
python benchmarks/conformal_benchmark.py --source lade \
    --lade-csv delivery_jl.csv --lade-csv delivery_yt.csv \
    --max-per-city 20000 --seeds 0,1,2,3,4

# Calibration-set size curve, same LaDe sample:
python benchmarks/calibration_curve.py --source lade \
    --lade-csv delivery_jl.csv --lade-csv delivery_yt.csv \
    --max-per-city 20000 --seeds 0,1,2,3,4
```

The script writes per-seed `summary.csv`, `levels.csv`, and
`segments.csv` plus mean/std tables to the output directory. Library
entry point: `delivery_time_quantiles.run_benchmark`.
