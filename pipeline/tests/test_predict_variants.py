import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from nutrition import NutritionTable  # noqa: E402
from predict import _variant_fields  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


class TestVariantFields(unittest.TestCase):
    def test_group_gets_variants(self):
        t = NutritionTable(REPO / "models" / "v1_25class" / "nutrition_density_table.json")
        f = _variant_fields(t, "red_meat", 100.0)
        self.assertEqual({v["variant"] for v in f["variants"]}, {"meat_loaf", "pork_chop", "steak"})

    def test_plain_food_adds_nothing(self):
        t = NutritionTable(REPO / "models" / "v1_25class" / "nutrition_density_table.json")
        self.assertEqual(_variant_fields(t, "pizza", 100.0), {})

    def test_28_class_table_adds_nothing(self):
        t = NutritionTable(REPO / "data" / "nutrition_density_table.json")
        self.assertEqual(_variant_fields(t, "steak", 100.0), {})


if __name__ == "__main__":
    unittest.main()
