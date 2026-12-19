import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from area_mass import AreaModel, area_cm2, cm_per_px, fit_area_calibration, fit_g_per_cm2  # noqa: E402

ROWS = {"pizza": {"density_g_per_cm3": 0.5}, "rice": {"density_g_per_cm3": 0.8}}


class TestGeometry(unittest.TestCase):
    def test_cm_per_px_is_distance_over_focal(self):
        self.assertAlmostEqual(cm_per_px(36.0, 450.0), 0.08)

    def test_area_of_mask(self):
        m = np.zeros((50, 50), bool)
        m[:10, :20] = True  # 200 px
        self.assertAlmostEqual(area_cm2(m, 0.1), 2.0)


class TestFit(unittest.TestCase):
    def test_median_grams_per_cm2_with_min_n(self):
        pairs = [("pizza", 100.0, 50.0)] * 8 + [("rice", 10.0, 9.0)] * 3
        self.assertEqual(fit_g_per_cm2(pairs, min_n=8), {"pizza": {"g_per_cm2": 0.5, "n": 8}})

    def test_zero_area_or_grams_skipped(self):
        pairs = [("pizza", 0.0, 50.0), ("pizza", 10.0, 0.0)] + [("pizza", 100.0, 40.0)] * 8
        self.assertEqual(fit_g_per_cm2(pairs, min_n=8)["pizza"]["n"], 8)

    def test_calibration_has_default_thickness_and_da_ratio(self):
        pairs = [("pizza", 100.0, 50.0)] * 8  # 0.5 g/cm2 / 0.5 g/cm3 -> 1.0 cm thick
        cal = fit_area_calibration(pairs, [2.0, 2.4, 2.2], ROWS, min_n=8)
        self.assertAlmostEqual(cal["default_thickness_cm"], 1.0)
        self.assertAlmostEqual(cal["da_distance_ratio"], 2.2)


class TestModel(unittest.TestCase):
    def _model(self):
        cal = {"foods": {"pizza": {"g_per_cm2": 0.5, "n": 8}}, "default_thickness_cm": 1.5, "da_distance_ratio": 2.2}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cal.json"
            p.write_text(json.dumps(cal))
            return AreaModel(p, ROWS)

    def test_fitted_food_uses_its_own_value(self):
        m = self._model()
        self.assertAlmostEqual(m.grams("pizza", 100.0), 50.0)
        self.assertEqual(m.source("pizza"), "fitted")

    def test_unfitted_food_uses_density_times_default_thickness(self):
        m = self._model()
        self.assertAlmostEqual(m.grams("rice", 10.0), 10.0 * 0.8 * 1.5)
        self.assertEqual(m.source("rice"), "thickness")

    def test_distance_from_depth_anything(self):
        self.assertAlmostEqual(self._model().true_distance_cm(88.0), 40.0)


class TestPairs(unittest.TestCase):
    def test_only_train_plates_with_every_food_boxed(self):
        from fit_area import pairs_from_rows
        from n5k_data import N5K_FOV_DEG
        from volume_estimator import focal_px

        base = {"img_w": "640", "true_plate_cm": "36", "da_ratio": "2.3", "area_px": "pizza:1000",
                "true_g_by_class": "pizza:80", "true_classes": "pizza", "det_classes": "pizza", "split": "train"}
        rows = [base, {**base, "split": "test"}, {**base, "det_classes": ""},
                {**base, "true_classes": "carrot|pizza", "true_g_by_class": "carrot:5|pizza:80"}]
        pairs, ratios = pairs_from_rows(rows)
        cm2 = 1000 * (36 / focal_px(640, N5K_FOV_DEG)) ** 2
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0][1], cm2)
        self.assertEqual(ratios, [2.3])


if __name__ == "__main__":
    unittest.main()
