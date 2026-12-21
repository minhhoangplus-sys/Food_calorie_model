import sys
import tempfile
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from phase4_n5k import STAND_CM, error_summary, guard_once, plate_grams  # noqa: E402


class TestPlateGrams(unittest.TestCase):
    def test_only_true_foods_count_and_names_add_up(self):
        items = [{"food_name": "pizza", "estimated_mass_g": 100.0}, {"food_name": "pizza", "estimated_mass_g": 0.0},
                 {"food_name": "carrot", "estimated_mass_g": 20.0}, {"food_name": "bacon", "estimated_mass_g": 50.0}]
        est, found = plate_grams(items, {"pizza": 120.0, "carrot": 30.0, "broccoli": 10.0})
        self.assertAlmostEqual(est, 120.0)  # bacon is not on the plate -> ignored for grams
        self.assertAlmostEqual(found, 2 / 3)  # broccoli missed


class TestErrorSummary(unittest.TestCase):
    def test_numbers(self):
        s = error_summary([110, 50, 100, 300], [100, 100, 100, 100])  # +10%, -50%, 0%, +200%
        self.assertAlmostEqual(s["median_abs_pct"], 30.0)
        self.assertAlmostEqual(s["median_signed_pct"], 5.0)
        self.assertAlmostEqual(s["within25_pct"], 50.0)
        self.assertAlmostEqual(s["mae"], (10 + 50 + 0 + 200) / 4)
        self.assertEqual(s["n"], 4)


class TestGuardOnce(unittest.TestCase):
    def test_test_split_runs_once(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "phase4_n5k_test.csv"
            guard_once("test", out)  # no file yet: fine
            out.write_text("x")
            with self.assertRaises(SystemExit):
                guard_once("test", out)
            guard_once("train", out)  # train can be re-run


class TestStand(unittest.TestCase):
    def test_stand_height_frozen_from_train(self):
        self.assertAlmostEqual(STAND_CM, 35.8)


if __name__ == "__main__":
    unittest.main()


class TestColumns(unittest.TestCase):
    def test_method_columns_never_overwrite_the_truth(self):
        from phase4_n5k import TRUTH_KEYS, WAYS

        for way in WAYS:
            for suffix in ("_g", "_kcal", "_found", "_dist_cm"):
                self.assertNotIn(way + suffix, TRUTH_KEYS)

    def test_plates_without_our_foods_are_left_out(self):
        from phase4_n5k import scored

        rows = [{"true_g": "0.0"}, {"true_g": "12.5"}]
        self.assertEqual(scored(rows), [{"true_g": "12.5"}])
