import unittest

import pandas as pd

from delivery_time_quantiles import generate_synthetic, validate
from delivery_time_quantiles.data import from_amazon_lastmile, from_lade
from delivery_time_quantiles.features import FeatureBuilder, haversine_km
from delivery_time_quantiles.schema import require_valid


class TestSchemaAndSynthetic(unittest.TestCase):
    def test_synthetic_is_valid_and_deterministic(self):
        a = generate_synthetic(n=200, seed=1)
        b = generate_synthetic(n=200, seed=1)
        self.assertEqual(validate(a, require_target=True), [])
        pd.testing.assert_frame_equal(a, b)

    def test_validation_catches_problems(self):
        df = generate_synthetic(n=50, seed=2)
        df.loc[0, "pickup_lat"] = 123.0
        df.loc[1, "order_id"] = df.loc[0, "order_id"]
        problems = validate(df)
        self.assertTrue(any("pickup_lat" in p for p in problems))
        self.assertTrue(any("duplicates" in p for p in problems))
        with self.assertRaises(ValueError):
            require_valid(df.drop(columns=["city"]))

    def test_haversine_known_distance(self):
        # New York to Chicago is roughly 1,145 km.
        d = haversine_km(40.7128, -74.0060, 41.8781, -87.6298)
        self.assertAlmostEqual(float(d), 1145, delta=25)

    def test_feature_builder_unseen_city(self):
        df = generate_synthetic(n=600, seed=3)
        train = df[df["city"] != "city_c"]
        builder = FeatureBuilder().fit(train)
        features = builder.transform(df[df["city"] == "city_c"])
        self.assertTrue((features[["city_city_a", "city_city_b"]] == 0).all().all())
        self.assertIn("distance_km", features.columns)
        self.assertIn("zone_density", features.columns)


class TestAdapters(unittest.TestCase):
    def test_amazon_lastmile_adapter(self):
        route_data = {
            "RouteID_1": {
                "station_code": "DXX1",
                "date_YYYY_MM_DD": "2026-01-05",
                "departure_time_utc": "2026-01-05T08:00:00Z",
                "stops": {
                    "s0": {"lat": 40.0, "lng": -74.0, "type": "Station"},
                    "s1": {"lat": 40.01, "lng": -74.01, "type": "Dropoff",
                           "service_time_seconds": 180},
                    "s2": {"lat": 40.02, "lng": -74.02, "type": "Dropoff"},
                },
            }
        }
        df = from_amazon_lastmile(route_data)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[0, "delivery_minutes"], 3.0)

    def test_lade_adapter(self):
        raw = pd.DataFrame({
            "package_id": ["p1", "p2"],
            "city": ["city_a", "city_a"],
            "accept_lat": [40.0, 40.0],
            "accept_lng": [-74.0, -74.0],
            "delivery_lat": [40.01, 40.02],
            "delivery_lng": [-74.01, -74.02],
            "accept_time": ["2026-01-05T08:00:00Z", "2026-01-05T09:00:00Z"],
            "delivery_time": ["2026-01-05T08:30:00Z", "2026-01-05T09:45:00Z"],
        })
        df = from_lade(raw)
        self.assertEqual(list(df["delivery_minutes"]), [30.0, 45.0])
        with self.assertRaises(ValueError):
            from_lade(raw.drop(columns=["accept_lat"]))


if __name__ == "__main__":
    unittest.main()
