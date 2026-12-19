"""Unit tests for the Step 5 geometry and nutrition maths.

Run from Food_calorie_model/:
    python -m unittest discover -s pipeline/tests -v

No models are loaded: every depth map here is synthetic, so the true answer is known.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from volume_estimator import (  # noqa: E402
    estimate_item,
    focal_px,
    height_map,
    plate_level,
    real_width_cm,
    volume_cm3,
)
from nutrition import NutritionTable, portion_preset  # noqa: E402

W = H = 1000
FOV = 70.0
F = focal_px(W, FOV)


def scene_with_block(plate_cm: float, side_cm: float, height_cm: float):
    """Flat plate at plate_cm with a square block of side_cm x side_cm x height_cm in the middle.

    Returns (depth map in cm, block mask, block box [x1, y1, x2, y2]).
    """
    depth = np.full((H, W), plate_cm, dtype=np.float32)
    top = plate_cm - height_cm
    side_px = int(round(side_cm * F / top))  # pixels the block's top covers at distance `top`
    x1 = y1 = (W - side_px) // 2
    x2 = y2 = x1 + side_px
    depth[y1:y2, x1:x2] = top
    mask = np.zeros((H, W), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return depth, mask, [x1, y1, x2, y2]


class FocalLength(unittest.TestCase):
    def test_70_degree_phone_camera(self):
        self.assertAlmostEqual(focal_px(1000, 70.0), 714.07, places=1)


class VolumeIsIndependentOfCameraDistance(unittest.TestCase):
    """A 5 x 5 x 2 cm block is 50 cm3 whether the camera is 40 cm or 80 cm away."""

    def check(self, plate_cm: float):
        depth, mask, box = scene_with_block(plate_cm, 5.0, 2.0)
        z_plate = plate_level(depth, box, [mask], ring_px=15)
        self.assertAlmostEqual(z_plate, plate_cm, places=3)
        vol, kept = volume_cm3(depth, mask, z_plate, F, h_min_cm=0.3, h_max_cm=15.0)
        self.assertGreater(kept, 0)
        self.assertAlmostEqual(vol, 50.0, delta=50.0 * 0.06)  # pixel rounding only

    def test_plate_at_40cm(self):
        self.check(40.0)

    def test_plate_at_80cm(self):
        self.check(80.0)


class MaskBeatsBox(unittest.TestCase):
    def test_triangle_mask_is_half_of_box(self):
        depth, full_mask, box = scene_with_block(40.0, 8.0, 2.0)
        x1, y1, x2, y2 = box
        tri = np.zeros_like(full_mask)
        for r in range(y1, y2):
            tri[r, x1 : x1 + (r - y1 + 1)] = True  # lower-left triangle of the square
        z_plate = plate_level(depth, box, [tri], ring_px=15)
        v_box, _ = volume_cm3(depth, full_mask, z_plate, F, 0.3, 15.0)
        v_tri, _ = volume_cm3(depth, tri, z_plate, F, 0.3, 15.0)
        self.assertAlmostEqual(v_tri / v_box, 0.5, delta=0.02)


class PlateLevel(unittest.TestCase):
    def test_neighbouring_food_in_the_ring_is_ignored(self):
        depth, mask, box = scene_with_block(40.0, 5.0, 2.0)
        x1, y1, x2, y2 = box
        # A taller neighbour touching the right side of the ring.
        neighbour = np.zeros_like(mask)
        neighbour[y1:y2, x2 : x2 + 40] = True
        depth[neighbour] = 35.0
        z = plate_level(depth, box, [mask, neighbour], ring_px=15)
        self.assertAlmostEqual(z, 40.0, places=3)

    def test_ring_is_clipped_at_the_image_edge(self):
        depth = np.full((100, 100), 30.0, dtype=np.float32)
        mask = np.zeros((100, 100), dtype=bool)
        mask[0:20, 0:20] = True
        self.assertAlmostEqual(plate_level(depth, [0, 0, 20, 20], [mask], ring_px=15), 30.0)


class HeightFilters(unittest.TestCase):
    def test_height_is_capped_and_never_negative(self):
        depth = np.array([[40.0, 39.0, 10.0, 45.0]], dtype=np.float32)
        h = height_map(depth, 40.0, h_max_cm=15.0)
        np.testing.assert_allclose(h, [[0.0, 1.0, 15.0, 0.0]])

    def test_pixels_below_h_min_add_nothing(self):
        depth = np.full((10, 10), 40.0, dtype=np.float32)
        depth[:5] = 39.8  # 0.2 cm: below the 0.3 cm filter
        mask = np.ones((10, 10), dtype=bool)
        vol, kept = volume_cm3(depth, mask, 40.0, F, 0.3, 15.0)
        self.assertEqual(kept, 0)
        self.assertEqual(vol, 0.0)


class RealWidth(unittest.TestCase):
    def test_box_width_in_cm(self):
        # 200 px wide at 40 cm with f = 714 px -> about 11.2 cm
        self.assertAlmostEqual(real_width_cm([100, 100, 300, 300], 40.0, F), 11.2, delta=0.05)


CFG = {
    "ring_px": 15,
    "h_min_cm": 0.3,
    "h_max_cm": 15.0,
    "min_kept_px": 50,
    "width_ok_cm": [2.0, 40.0],
}


class EstimateItem(unittest.TestCase):
    def test_plausible_block_uses_depth(self):
        depth, mask, box = scene_with_block(40.0, 5.0, 2.0)
        r = estimate_item(depth, mask, box, [mask], F, CFG)
        self.assertEqual(r["volume_source"], "depth")
        self.assertAlmostEqual(r["volume_cm3"], 50.0, delta=3.0)

    def test_too_wide_triggers_fallback(self):
        depth, mask, box = scene_with_block(40.0, 5.0, 2.0)
        huge = [0, 0, 999, 999]  # about 56 cm wide at 40 cm
        r = estimate_item(depth, mask, huge, [mask], F, CFG)
        self.assertEqual(r["volume_source"], "fallback")
        self.assertIn("width", r["fallback_reason"])

    def test_flat_food_triggers_fallback(self):
        depth = np.full((H, W), 40.0, dtype=np.float32)
        mask = np.zeros((H, W), dtype=bool)
        mask[400:600, 400:600] = True
        r = estimate_item(depth, mask, [400, 400, 600, 600], [mask], F, CFG)
        self.assertEqual(r["volume_source"], "fallback")


class Nutrition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.table = NutritionTable(root / "data" / "nutrition_density_table.json")

    def test_rice_maths(self):
        # 113 cm3 of white rice: x 0.73 g/cm3 = 82.5 g, x 130 kcal/100 g = 107 kcal
        r = self.table.from_volume("white_rice", 113.0)
        self.assertAlmostEqual(r["estimated_mass_g"], 82.5, delta=0.1)
        self.assertAlmostEqual(r["kcal"], 107.2, delta=0.2)
        self.assertEqual(r["portion_preset"], "Small")

    def test_fallback_uses_standard_serving(self):
        r = self.table.standard_serving("white_rice")
        self.assertEqual(r["estimated_mass_g"], 158.0)
        self.assertEqual(r["portion_preset"], "Standard")

    def test_portion_boundaries(self):
        self.assertEqual(portion_preset(79.9, 100.0), "Small")
        self.assertEqual(portion_preset(80.0, 100.0), "Standard")
        self.assertEqual(portion_preset(120.0, 100.0), "Standard")
        self.assertEqual(portion_preset(120.1, 100.0), "Large")

    def test_mass_ratio_check(self):
        self.assertTrue(self.table.mass_is_plausible("white_rice", 158.0, (0.1, 5.0)))
        self.assertFalse(self.table.mass_is_plausible("white_rice", 5.0, (0.1, 5.0)))
        self.assertFalse(self.table.mass_is_plausible("white_rice", 2000.0, (0.1, 5.0)))

    def test_all_28_classes_by_yolo_id(self):
        self.assertEqual(len(self.table.by_id), 28)
        self.assertEqual(self.table.by_id[0], "avocado")
        self.assertEqual(self.table.by_id[27], "yeast_bread")


if __name__ == "__main__":
    unittest.main()
