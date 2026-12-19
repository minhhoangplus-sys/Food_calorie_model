import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_nutrition5k import anchor_scale, calibrate, det_recall, dish_errors, grams_by_class, tune_anchor  # noqa: E402
from test_volume_math import CFG, F, scene_with_block  # noqa: E402

TABLE = SimpleNamespace(by_id={0: "white_rice"}, rows={"white_rice": {"density_g_per_cm3": 1.0}})


class TestEval(unittest.TestCase):
    def test_grams_by_class_block(self):
        depth, mask, box = scene_with_block(40.0, 5.0, 2.0)
        g = grams_by_class(depth, np.array([box], float), np.array([0]), [mask], F, CFG, TABLE)
        self.assertAlmostEqual(g["white_rice"], 50.0, delta=50.0 * 0.06)

    def test_anchor_scale(self):
        depth, mask, box = scene_with_block(40.0, 5.0, 2.0)
        s = anchor_scale(depth, np.array([box], float), [mask], 15, 20.0)
        self.assertAlmostEqual(s, 0.5, places=3)

    def test_dish_errors_counts_missed_class(self):
        e = dish_errors({"pizza": 100.0, "carrot": 50.0}, {"pizza": 120.0})
        self.assertEqual(e["true_g"], 150.0)
        self.assertEqual(e["est_g"], 120.0)
        self.assertEqual(e["abs_err_g"], 30.0)
        self.assertAlmostEqual(e["recall"], 0.5)
        self.assertAlmostEqual(e["pct_err"], -20.0)

    def test_det_recall_ignores_volume(self):
        self.assertAlmostEqual(det_recall("pizza|carrot", "pizza|waffle"), 0.5)
        self.assertEqual(det_recall("pizza", ""), 0.0)

    def test_tune_anchor_picks_min_and_flags_flat(self):
        true = [100.0, 200.0]
        est = {20: [100.0, 200.0], 25: [150.0, 300.0], 30: [50.0, 90.0]}
        best, flat = tune_anchor(true, est)
        self.assertEqual(best, 20)
        self.assertFalse(flat)
        best, flat = tune_anchor(true, {20: [0.0, 0.0], 25: [0.0, 0.0]})
        self.assertTrue(flat)

    def test_calibrate_applies_only_listed_factors(self):
        t = SimpleNamespace(factors={"broccoli": 0.5})
        self.assertEqual(calibrate({"broccoli": 100.0, "carrot": 10.0}, t), {"broccoli": 50.0, "carrot": 10.0})
        self.assertEqual(calibrate({"carrot": 10.0}, TABLE), {"carrot": 10.0})

    def test_dish_errors_nothing_detected(self):
        e = dish_errors({"pizza": 100.0}, {})
        self.assertEqual(e["est_g"], 0.0)
        self.assertEqual(e["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
