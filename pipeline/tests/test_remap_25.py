import sys
import tempfile
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from remap_25 import DEFAULT_MAPPING_CSV, load_mapping, remap_ingredient_map, remap_label_text  # noqa: E402


class TestRemap(unittest.TestCase):
    def setUp(self):
        self.m = load_mapping(DEFAULT_MAPPING_CSV)

    def test_sizes_and_merges(self):
        self.assertEqual(len(self.m.new_names), 25)
        self.assertEqual(self.m.old_id_to_new[8], 8)   # chicken_breast -> chicken
        self.assertEqual(self.m.old_id_to_new[10], 8)  # chicken_thigh -> chicken
        for old in (18, 22, 24):                        # meat_loaf, pork_chop, steak -> red_meat
            self.assertEqual(self.m.old_id_to_new[old], 20)
        self.assertEqual(self.m.old_id_to_new[27], 24)  # yeast_bread
        self.assertEqual(len(self.m.old_id_to_new), 28)

    def test_names(self):
        self.assertEqual(self.m.old_name_to_new["steak"], "red_meat")
        self.assertEqual(self.m.old_name_to_new["pizza"], "pizza")
        self.assertEqual(self.m.new_names[20], "red_meat")

    def test_remap_label_text_keeps_geometry(self):
        txt = "10 0.5 0.5 0.2 0.2\n24 0.1 0.2 0.3 0.4\n"
        out = remap_label_text(txt, self.m)
        self.assertEqual(out, "8 0.5 0.5 0.2 0.2\n20 0.1 0.2 0.3 0.4\n")

    def test_remap_empty_label(self):
        self.assertEqual(remap_label_text("", self.m), "")

    def test_unknown_id_raises(self):
        with self.assertRaises(KeyError):
            remap_label_text("99 0.1 0.1 0.1 0.1\n", self.m)

    def test_ingredient_map(self):
        old = {"steak": "steak", "beef": "steak", "chicken thighs": "chicken_thigh", "pizza": "pizza"}
        new = remap_ingredient_map(old, self.m)
        self.assertEqual(new, {"steak": "red_meat", "beef": "red_meat", "chicken thighs": "chicken", "pizza": "pizza"})


if __name__ == "__main__":
    unittest.main()
