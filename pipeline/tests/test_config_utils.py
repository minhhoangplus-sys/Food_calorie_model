import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from config_utils import DEFAULT_CONFIG, CONFIG_28, load_config, paths_from_config  # noqa: E402


class TestConfigUtils(unittest.TestCase):
    def test_default_is_25_class(self):
        cfg = load_config(None)
        p = paths_from_config(cfg)
        self.assertTrue(str(p["nutrition_table"]).endswith("models/v1_25class/nutrition_density_table.json"))
        self.assertTrue(str(p["area_calibration"]).endswith("data/area_calibration_25_clean_lensfix.json"))
        self.assertTrue(str(p["density_calibration"]).endswith("data/density_calibration_25.json"))
        self.assertTrue(p["nutrition_table"].is_absolute())

    def test_default_distance_is_fixed_30cm(self):
        cam = load_config(None)["camera"]
        self.assertEqual(cam["distance_source"], "fixed")
        self.assertEqual(float(cam["camera_distance_cm"]), 30.0)

    def test_28_config_keeps_old_paths(self):
        p = paths_from_config(load_config(CONFIG_28))
        self.assertTrue(str(p["nutrition_table"]).endswith("data/nutrition_density_table.json"))
        self.assertTrue(str(p["area_calibration"]).endswith("data/area_calibration.json"))
        self.assertTrue(str(p["yolo_weights"]).endswith("models/best_n5k.pt"))

    def test_both_configs_point_at_existing_tables(self):
        for c in (DEFAULT_CONFIG, CONFIG_28):
            self.assertTrue(paths_from_config(load_config(c))["nutrition_table"].exists())


if __name__ == "__main__":
    unittest.main()
