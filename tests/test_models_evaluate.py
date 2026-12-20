import unittest

import numpy as np

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    coverage,
    coverage_width_curve,
    evaluate,
    evaluate_by_segment,
    generate_synthetic,
    pinball_loss,
)
from delivery_time_quantiles.evaluate import cross_city_split, time_split


class TestMetrics(unittest.TestCase):
    def test_pinball_loss_optimum_and_symmetry(self):
        y = np.array([10.0, 20.0, 30.0])
        self.assertAlmostEqual(pinball_loss(y, y, 0.5), 0.0)
        # Under-prediction hurts more at high quantiles.
        self.assertGreater(
            pinball_loss(y, y - 5, 0.9), pinball_loss(y, y - 5, 0.1)
        )

    def test_coverage(self):
        self.assertEqual(coverage([1, 2, 3], [0, 0, 4], [2, 2, 5]), 2 / 3)

    def test_coverage_width_curve_on_synthetic_data(self):
        # Synthetic data only: wider intervals must cover at least as
        # much and be wider, and rows come back sorted by level.
        df = generate_synthetic(n=500, seed=7)
        y = df["delivery_minutes"].to_numpy(dtype=float)
        centre = np.median(y)
        curve = coverage_width_curve(
            y,
            {
                0.9: (np.full_like(y, centre - 30), np.full_like(y, centre + 30)),
                0.5: (np.full_like(y, centre - 5), np.full_like(y, centre + 5)),
            },
        )
        self.assertEqual(list(curve["nominal_coverage"]), [0.5, 0.9])
        self.assertEqual(list(curve["mean_width_minutes"]), [10.0, 60.0])
        self.assertLessEqual(curve.loc[0, "coverage"], curve.loc[1, "coverage"])
        self.assertTrue((curve["n"] == len(y)).all())

    def test_coverage_width_curve_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0], {})
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0], {1.5: ([0.0], [2.0])})
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0, 2.0], {0.8: ([0.0], [2.0])})
        with self.assertRaises(ValueError):
            coverage_width_curve([1.0], {0.8: ([2.0], [0.0])})


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic(n=2500, seed=42)
        cls.train, cls.test = time_split(cls.df)
        cls.model = QuantileDeliveryModel().fit(cls.train)
        cls.predictions = cls.model.predict(cls.test)

    def test_predictions_ordered_and_positive(self):
        values = self.predictions.to_numpy()
        self.assertTrue((values > 0).all())
        self.assertTrue((values[:, 0] <= values[:, 1]).all())
        self.assertTrue((values[:, 1] <= values[:, 2]).all())

    def test_interval_coverage_near_nominal(self):
        metrics = evaluate(self.test, self.predictions)
        self.assertGreater(metrics["interval_coverage"], 0.70)
        self.assertLess(metrics["interval_coverage"], 0.92)
        # Median forecast should be much better than predicting the mean.
        naive_mae = np.mean(
            np.abs(self.test["delivery_minutes"] - self.train["delivery_minutes"].mean())
        )
        self.assertLess(metrics["mae_minutes"], naive_mae)

    def test_evaluate_by_segment(self):
        by_city = evaluate_by_segment(self.test, self.predictions, "city")
        self.assertEqual(len(by_city), 3)
        self.assertIn("pinball_p50", by_city.columns)

    def test_cross_city_split(self):
        train, test = cross_city_split(self.df, "city_c")
        self.assertNotIn("city_c", set(train["city"]))
        model = QuantileDeliveryModel().fit(train)
        metrics = evaluate(test, model.predict(test))
        self.assertGreater(metrics["mae_minutes"], 0)
        with self.assertRaises(ValueError):
            cross_city_split(self.df, "nowhere")


if __name__ == "__main__":
    unittest.main()
