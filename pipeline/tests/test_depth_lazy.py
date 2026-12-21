import sys
import types
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from predict import MealPredictor, needs_depth  # noqa: E402


class TestNeedsDepth(unittest.TestCase):
    def test_area_fixed_needs_no_depth(self):
        self.assertFalse(needs_depth("area", "fixed"))

    def test_area_depth_anything_needs_depth(self):
        self.assertTrue(needs_depth("area", "depth_anything"))

    def test_volume_always_needs_depth(self):
        self.assertTrue(needs_depth("volume", "fixed"))
        self.assertTrue(needs_depth("volume", "depth_anything"))

    def test_missing_source_means_depth_anything(self):
        self.assertTrue(needs_depth("area", None))


class TestLazyDepthModel(unittest.TestCase):
    def test_loaded_only_on_first_use_and_once(self):
        calls = []

        class FakeDepth:
            def __init__(self, name):
                calls.append(name)

        fake_mod = types.ModuleType("depth_estimator")
        fake_mod.DepthEstimator = FakeDepth
        saved = sys.modules.get("depth_estimator")
        sys.modules["depth_estimator"] = fake_mod
        try:
            mp = MealPredictor.__new__(MealPredictor)
            mp.cfg = {"models": {"depth_model": "some/model"}}
            mp._depth = None
            self.assertEqual(calls, [])  # nothing loaded yet
            first = mp.depth
            second = mp.depth
            self.assertIs(first, second)
            self.assertEqual(calls, ["some/model"])
        finally:
            if saved is None:
                sys.modules.pop("depth_estimator", None)
            else:
                sys.modules["depth_estimator"] = saved


if __name__ == "__main__":
    unittest.main()
