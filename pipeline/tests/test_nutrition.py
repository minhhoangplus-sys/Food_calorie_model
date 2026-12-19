import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from nutrition import NutritionTable  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
T28 = REPO / "data" / "nutrition_density_table.json"
T25 = REPO / "models" / "v1_25class" / "nutrition_density_table.json"


class TestFlat28(unittest.TestCase):
    def test_flat_format_unchanged(self):
        t = NutritionTable(T28)
        self.assertEqual(len(t.rows), 28)
        self.assertEqual(t.by_id[8], "chicken_breast")
        self.assertEqual(t.variants("steak"), {})
        self.assertEqual(t.variant_kcals("steak", 100.0), [])
        self.assertIn("kcal", t.from_mass("steak", 100.0))


class TestNested25(unittest.TestCase):
    def setUp(self):
        self.t = NutritionTable(T25)

    def test_rows_and_ids(self):
        self.assertEqual(len(self.t.rows), 25)
        self.assertEqual(self.t.by_id[8], "chicken")
        self.assertEqual(self.t.by_id[20], "red_meat")

    def test_group_uses_group_default(self):
        r = self.t.rows["chicken"]
        out = self.t.from_mass("chicken", 100.0)
        self.assertAlmostEqual(out["kcal"], r["kcal_per_100g"], places=1)
        self.assertEqual(self.t.standard_serving("chicken")["estimated_mass_g"], round(r["standard_serving_g"], 1))

    def test_variants(self):
        v = self.t.variants("chicken")
        self.assertEqual(set(v), {"chicken_breast", "chicken_thigh"})
        self.assertEqual(v["chicken_breast"]["kcal_per_100g"], 165.0)
        self.assertEqual(set(self.t.variants("red_meat")), {"meat_loaf", "pork_chop", "steak"})
        self.assertEqual(self.t.variants("pizza"), {})

    def test_variant_kcals_for_grams(self):
        out = {d["variant"]: d for d in self.t.variant_kcals("chicken", 200.0)}
        self.assertAlmostEqual(out["chicken_breast"]["kcal"], 330.0, places=1)
        self.assertAlmostEqual(out["chicken_thigh"]["kcal"], 464.0, places=1)
        self.assertEqual(out["chicken_breast"]["kcal_per_100g"], 165.0)

    def test_density_factor(self):
        self.assertAlmostEqual(self.t.effective_density("chicken"), self.t.rows["chicken"]["density_g_per_cm3"])


if __name__ == "__main__":
    unittest.main()
