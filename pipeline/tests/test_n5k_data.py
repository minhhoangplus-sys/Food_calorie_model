import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from n5k_data import class_grams, load_depth_cm, mapped_fraction, parse_dish_line  # noqa: E402

LINE = "dish_1,300,200,1,2,3,ingr_1,white rice,150,195,0,40,4,ingr_2,salt,1,0,0,0,0"


class TestParse(unittest.TestCase):
    def test_parse_and_map(self):
        d = parse_dish_line(LINE)
        self.assertEqual(d.dish_id, "dish_1")
        self.assertEqual(len(d.ingredients), 2)
        self.assertEqual(class_grams(d), {"white_rice": 150.0})
        self.assertAlmostEqual(mapped_fraction(d), 0.75)

    def test_name_normalised(self):
        d = parse_dish_line("dish_2,100,100,0,0,0,ingr_9,  Cheese Pizza ,100,100,0,0,0")
        self.assertEqual(class_grams(d), {"pizza": 100.0})

    def test_bad_line(self):
        self.assertIsNone(parse_dish_line("bad"))


class TestDepth(unittest.TestCase):
    def test_load_depth_fills_zero(self):
        import cv2

        raw = np.array([[3500, 0], [3600, 3700]], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "d.png"
            cv2.imwrite(str(p), raw)
            cm = load_depth_cm(p)
        self.assertEqual(cm.shape, (2, 2))
        self.assertAlmostEqual(float(cm[0, 0]), 35.0)
        self.assertAlmostEqual(float(cm[1, 1]), 37.0)
        self.assertTrue(35.0 <= float(cm[0, 1]) <= 37.0)


if __name__ == "__main__":
    unittest.main()


class TestIngredientMap25(unittest.TestCase):
    def test_merge_map(self):
        from n5k_data import INGR_TO_CLASS, INGR_TO_CLASS_25, class_grams, ingredient_map_for

        self.assertEqual(INGR_TO_CLASS["steak"], "steak")  # 28c map untouched
        self.assertEqual(INGR_TO_CLASS_25["steak"], "red_meat")
        self.assertEqual(INGR_TO_CLASS_25["chicken thighs"], "chicken")
        self.assertEqual(set(INGR_TO_CLASS_25), set(INGR_TO_CLASS))
        self.assertIs(ingredient_map_for(["avocado", "chicken", "red_meat"]), INGR_TO_CLASS_25)
        self.assertIs(ingredient_map_for(["avocado", "chicken_breast", "steak"]), INGR_TO_CLASS)
        d = parse_dish_line("dish_3,500,400,0,0,0,i1,chicken breast,100,1,0,0,0,i2,chicken thighs,50,1,0,0,0,i3,beef,200,1,0,0,0")
        self.assertEqual(class_grams(d), {"chicken_breast": 100.0, "chicken_thigh": 50.0, "steak": 200.0})
        self.assertEqual(class_grams(d, INGR_TO_CLASS_25), {"chicken": 150.0, "red_meat": 200.0})
        self.assertAlmostEqual(mapped_fraction(d, INGR_TO_CLASS_25), 350 / 400)


class TestN5kLens(unittest.TestCase):
    def test_640x480_focal_is_cropped_not_wide(self):
        # RealSense D435 colour at 640x480 is a 4:3 crop of the 16:9 sensor: fx ~ 608-617 px (HFOV ~55 deg),
        # not 462 px (the 69.4 deg 16:9 spec). Checked: round N5k bowls are round (w/h ~1.0, not 0.75).
        from n5k_data import N5K_FOV_DEG
        from volume_estimator import focal_px

        self.assertGreater(focal_px(640, N5K_FOV_DEG), 605)
        self.assertLess(focal_px(640, N5K_FOV_DEG), 625)
