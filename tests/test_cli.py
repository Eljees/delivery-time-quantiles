import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from delivery_time_quantiles import generate_synthetic


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "delivery_time_quantiles.cli", *args],
            capture_output=True, text=True, timeout=300,
        )

    def test_demo_runs(self):
        result = self.run_cli("demo", "--n", "1200")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("interval_coverage", result.stdout)
        self.assertIn("Cross-city", result.stdout)

    def test_train_predict_evaluate_roundtrip(self):
        df = generate_synthetic(n=1200, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv = tmp / "data.csv"
            df.to_csv(csv, index=False)
            model = tmp / "model.pkl"
            result = self.run_cli("train", "--csv", str(csv), "--out", str(model))
            self.assertEqual(result.returncode, 0, result.stderr)
            out = tmp / "preds.csv"
            result = self.run_cli(
                "predict", "--model", str(model), "--csv", str(csv),
                "--out", str(out),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("p50", out.read_text().splitlines()[0])
            result = self.run_cli(
                "evaluate", "--model", str(model), "--csv", str(csv)
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mae_minutes", result.stdout)


if __name__ == "__main__":
    unittest.main()
