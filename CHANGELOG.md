# Changelog

## 0.2.0

- Conformal benchmark harness (`run_benchmark`, `summarise`,
  `constant_quantile_predictions`) comparing constant-quantile,
  uncalibrated, and split-conformal methods on chronological and
  cross-city splits over multiple seeds, with a coverage-width curve
  and per-segment breakdowns. Results on public LaDe data (Jilin and
  Yantai) and labelled synthetic data in docs/benchmark.md, reproduced
  by benchmarks/conformal_benchmark.py.
- LaDe adapter now handles the published LaDe-D CSV shape: accept GPS
  coordinates, bare lat/lng stop coordinates, aoi_id zones, and
  yearless timestamps (placeholder year). Optional
  `drop_incomplete=True` drops rows missing coordinates or timestamps.
- `QuantileDeliveryModel(calibrate=False)` for the uncalibrated
  quantile-regression baseline.

## 0.1.0

- Initial release: schema validation, synthetic data generator, feature
  engineering (distance, time-of-day, load, zone density), gradient-boosted
  quantile regression with split-conformal interval calibration, evaluation
  (pinball loss, coverage, MAE by segment, chronological and cross-city
  splits), Amazon Last Mile and LaDe adapters, and the `dtq` CLI.
