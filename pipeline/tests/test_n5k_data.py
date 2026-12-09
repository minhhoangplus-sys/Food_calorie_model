import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

