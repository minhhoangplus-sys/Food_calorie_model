import sys
import tempfile
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from step6_vfn_test import guard_once, image_kind, iou, kcal_standard, match_image  # noqa: E402


class TestIou(unittest.TestCase):
    def test_values(self):
        self.assertAlmostEqual(iou([0, 0, 2, 2], [0, 0, 2, 2]), 1.0)
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 0, 3, 2]), 2 / 6)
        self.assertAlmostEqual(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0.0)


class TestMatch(unittest.TestCase):
    def test_correct_wrong_missed_extra(self):
        gts = [(0, [0, 0, 10, 10]), (1, [20, 20, 30, 30]), (2, [40, 40, 50, 50])]
        preds = [(0, [0, 0, 10, 10], 0.9),  # right food, right place
                 (5, [20, 20, 30, 31], 0.8),  # right place, wrong name
                 (3, [70, 70, 80, 80], 0.5)]  # nothing there
        m = match_image(preds, gts, 0.5)
        self.assertEqual((m["correct"], m["wrong_label"], m["missed"], m["extra"]), (1, 1, 1, 1))
        self.assertEqual(m["corrections"], 3)
        self.assertEqual(m["confusions"], [(1, 5)])  # (true class, predicted class)

    def test_one_to_one(self):
        gts = [(0, [0, 0, 10, 10])]
        preds = [(0, [0, 0, 10, 10], 0.9), (0, [0, 0, 10, 9], 0.8)]  # second box is a duplicate -> extra
        m = match_image(preds, gts, 0.5)
        self.assertEqual((m["correct"], m["extra"]), (1, 1))

    def test_low_overlap_is_not_a_match(self):
        m = match_image([(0, [0, 0, 10, 10], 0.9)], [(0, [8, 8, 18, 18])], 0.5)
        self.assertEqual((m["correct"], m["missed"], m["extra"]), (0, 1, 1))


class TestKind(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(image_kind([3]), "single")
        self.assertEqual(image_kind([3, 3]), "same_class")
        self.assertEqual(image_kind([3, 4, 4]), "multi_class")


class TestKcal(unittest.TestCase):
    def test_standard_serving(self):
        rows = {"a": {"standard_serving_g": 100.0, "kcal_per_100g": 50.0},
                "b": {"standard_serving_g": 200.0, "kcal_per_100g": 10.0}}
        self.assertAlmostEqual(kcal_standard(["a", "b", "a"], rows), 50 + 20 + 50)


class TestGuard(unittest.TestCase):
    def test_test_runs_once(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "step6_vfn_test.csv"
            guard_once("test", out)
            out.write_text("x")
            with self.assertRaises(SystemExit):
                guard_once("test", out)
            guard_once("val", out)


if __name__ == "__main__":
    unittest.main()
