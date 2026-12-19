import json
import sys
import tempfile
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from calibrate_density import fit_factors  # noqa: E402
from nutrition import NutritionTable  # noqa: E402

TABLE = Path(__file__).resolve().parents[2] / "data" / "nutrition_density_table.json"


class TestFit(unittest.TestCase):
    def test_median_true_over_est_and_min_n(self):
        pairs = [("broccoli", 200.0, 100.0)] * 8 + [("bacon", 400.0, 100.0)] * 2
        self.assertEqual(fit_factors(pairs, min_n=8), {"broccoli": {"factor": 0.5, "n": 8}})

    def test_zero_estimates_ignored(self):
        pairs = [("carrot", 0.0, 50.0)] + [("carrot", 100.0, 110.0)] * 8
        self.assertAlmostEqual(fit_factors(pairs, min_n=8)["carrot"]["factor"], 1.1)


class TestCalibratedTable(unittest.TestCase):
    def test_factor_scales_density_only_for_listed_food(self):
        with tempfile.TemporaryDirectory() as td:
            cal = Path(td) / "cal.json"
            cal.write_text(json.dumps({"broccoli": {"factor": 0.5, "n": 8}}))
            t = NutritionTable(TABLE, calibration_path=cal)
        self.assertAlmostEqual(t.effective_density("broccoli"), 0.275)
        self.assertAlmostEqual(t.from_volume("broccoli", 100.0)["estimated_mass_g"], 27.5)
        self.assertAlmostEqual(t.effective_density("carrot"), 0.65)

    def test_no_calibration_is_unchanged(self):
        t = NutritionTable(TABLE)
        self.assertAlmostEqual(t.effective_density("broccoli"), 0.55)


if __name__ == "__main__":
    unittest.main()
