import unittest

import numpy as np

from delivery_time_quantiles import (
    QuantileDeliveryModel,
    coverage,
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
