import unittest

import pandas as pd

from delivery_time_quantiles import QuantileDeliveryModel, generate_synthetic
from delivery_time_quantiles.benchmark import (
    constant_quantile_predictions,
    run_benchmark,
    run_calibration_curve,
    summarise,
)
from delivery_time_quantiles.data import from_lade


class TestLadeRealShape(unittest.TestCase):
    def test_published_lade_d_columns(self):
        # Shape of the published LaDe-D CSVs: accept GPS position, bare
        # lat/lng stop, aoi_id, yearless timestamps.
        raw = pd.DataFrame({
            "order_id": [1, 2, 3],
            "region_id": [31, 31, 31],
            "city": ["Jilin", "Jilin", "Jilin"],
            "lng": [126.57, 126.58, 126.59],
            "lat": [43.84, 43.85, 43.86],
            "aoi_id": [94, 94, 95],
            "accept_time": ["09-25 08:08:00", "09-25 09:00:00", "09-25 23:30:00"],
            "accept_gps_lng": [126.566, 126.566, 126.566],
            "accept_gps_lat": [43.871, 43.871, 43.871],
            "delivery_time": ["09-25 11:32:00", "09-25 10:00:00", "09-26 00:30:00"],
        })
        df = from_lade(raw)
        self.assertEqual(list(df["delivery_minutes"]), [204.0, 60.0, 60.0])
        self.assertEqual(list(df["dropoff_lat"]), [43.84, 43.85, 43.86])
        self.assertEqual(list(df["zone_id"]), [94, 94, 95])
        self.assertEqual(df["pickup_time"].iloc[0].month, 9)

    def test_drop_incomplete(self):
        raw = pd.DataFrame({
            "order_id": [1, 2],
            "city": ["Jilin", "Jilin"],
            "lng": [126.57, 126.58],
            "lat": [43.84, 43.85],
            "aoi_id": [94, 94],
            "accept_time": ["09-25 08:08:00", "09-25 09:00:00"],
            "accept_gps_lng": [126.566, None],
            "accept_gps_lat": [43.871, None],
            "delivery_time": ["09-25 11:32:00", "09-25 10:00:00"],
        })
        with self.assertRaises(ValueError):
            from_lade(raw)
        self.assertEqual(len(from_lade(raw, drop_incomplete=True)), 1)


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic data only: this checks the harness, not any real
        # delivery network.
        df = generate_synthetic(n=1200, seed=11)
        cls.results = run_benchmark(df, seeds=(0, 1), levels=(0.5, 0.8))

    def test_summary_covers_methods_and_splits(self):
        summary = self.results["summary"]
        self.assertEqual(
            set(summary["method"]),
            {"constant_quantile", "quantile_uncalibrated", "quantile_conformal"},
        )
        self.assertIn("chronological", set(summary["split"]))
        self.assertTrue(
            any(s.startswith("cross_city:") for s in summary["split"])
        )
        for column in (
            "mae_minutes", "pinball_p10", "pinball_p50", "pinball_p90",
            "interval_coverage", "mean_interval_width_minutes",
            "nominal_coverage", "coverage_gap",
        ):
            self.assertIn(column, summary.columns)
        self.assertTrue(summary["mae_minutes"].gt(0).all())

    def test_levels_and_segments(self):
        levels = self.results["levels"]
        self.assertEqual(set(levels["nominal_coverage"]), {0.5, 0.8})
        wider = levels.groupby("nominal_coverage")["mean_width_minutes"].mean()
        self.assertGreater(wider.loc[0.8], wider.loc[0.5])
        segments = self.results["segments"]
        self.assertEqual(set(segments["segment"]), {"city", "rush_hour"})
        table = summarise(self.results["summary"], ["split", "method"])
        self.assertIn("mae_minutes_mean", table.columns)
        self.assertTrue((table["seeds"] == 2).all())

    def test_constant_quantile_baseline_is_constant(self):
        df = generate_synthetic(n=400, seed=5)
        predictions = constant_quantile_predictions(df.iloc[:300], df.iloc[300:])
        self.assertTrue((predictions.nunique() == 1).all())

    def test_uncalibrated_model_has_zero_adjustment(self):
        df = generate_synthetic(n=900, seed=6)
        model = QuantileDeliveryModel(calibrate=False).fit(df)
        self.assertEqual(model.conformal_adjustment_, 0.0)
        predictions = model.predict(df)
        self.assertTrue((predictions["p10"] <= predictions["p90"]).all())

    def test_calibrate_on_recalibrates_without_refitting(self):
        # Synthetic data only: this checks the mechanics, not any real
        # delivery network. Recalibrating on labelled local rows must
        # set a finite adjustment and leave the median untouched.
        df = generate_synthetic(n=2000, seed=7)
        model = QuantileDeliveryModel(calibrate=False).fit(df.iloc[:1500])
        before = model.predict(df.iloc[1500:])
        adjustment = model.calibrate_on(df.iloc[1500:])
        after = model.predict(df.iloc[1500:])
        self.assertEqual(adjustment, model.conformal_adjustment_)
        self.assertTrue(abs(adjustment) < 1e6)
        self.assertTrue((before["p50"] == after["p50"]).all())
        with self.assertRaises(RuntimeError):
            QuantileDeliveryModel().calibrate_on(df)


class TestCalibrationCurve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic data only, sized so the largest calibration size
        # fits inside every pool.
        df = generate_synthetic(n=6000, seed=13)
        cls.curve = run_calibration_curve(
            df, seeds=(0, 1), sizes=(0, 100, 500)
        )

    def test_curve_shape_and_settings(self):
        curve = self.curve
        self.assertEqual(set(curve["setting"]), {"chronological", "cross_city"})
        self.assertEqual(set(curve["calibration_n"]), {0, 100, 500})
        # Chronological plus one cross-city target per synthetic city,
        # for each seed and size.
        targets = curve.groupby("setting")["target"].nunique()
        self.assertEqual(targets.loc["chronological"], 1)
        self.assertGreaterEqual(targets.loc["cross_city"], 2)
        self.assertEqual(
            len(curve), 2 * 3 * (1 + targets.loc["cross_city"])
        )
        self.assertTrue(curve["interval_coverage"].between(0, 1).all())
        self.assertTrue((curve["mean_interval_width_minutes"] > 0).all())
        # Test rows are never calibration rows: pool plus test is the
        # target frame, and the largest size fits in the pool.
        self.assertTrue((curve["calibration_n"] <= curve["n_pool"]).all())

    def test_mae_does_not_move_with_calibration_size(self):
        # Calibration only widens or narrows the outer interval; the
        # median, and therefore MAE, is fixed within a seed and target.
        grouped = self.curve.groupby(["setting", "target", "seed"])[
            "mae_minutes"
        ].nunique()
        self.assertTrue((grouped == 1).all())

    def test_sizes_must_include_zero(self):
        df = generate_synthetic(n=600, seed=3)
        with self.assertRaises(ValueError):
            run_calibration_curve(df, seeds=(0,), sizes=(100,))


if __name__ == "__main__":
    unittest.main()
