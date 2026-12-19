import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from predict import decide_masses  # noqa: E402

SERV = {"broccoli": 156.0, "baked_potato": 315.0, "red_meat": 150.0}


def run(names, px, grams, gentle=True):
    return decide_masses(names, px, grams, SERV, min_px=50, ratio_ok=(0.1, 5.0), distance_ok=True, gentle=gentle)


class TestGentleFallback(unittest.TestCase):
    def test_normal_measurement_kept(self):
        d = run(["broccoli"], [5000], [40.0])
        self.assertEqual(d[0]["source"], "area")
        self.assertEqual(d[0]["mass_g"], 40.0)

    def test_empty_box_next_to_measured_same_food_is_duplicate(self):
        d = run(["broccoli", "broccoli", "broccoli"], [5000, 0, 3], [40.0, 0.0, 0.1])
        self.assertEqual([x["source"] for x in d], ["area", "duplicate", "duplicate"])
        self.assertEqual([x["mass_g"] for x in d], [40.0, 0.0, 0.0])

    def test_many_empty_boxes_of_unmeasured_food_give_one_serving(self):
        d = run(["red_meat", "broccoli", "broccoli", "broccoli"], [9000, 0, 1, 2], [150.0, 0, 0, 0])
        self.assertEqual([x["source"] for x in d], ["area", "fallback", "duplicate", "duplicate"])
        self.assertEqual(sum(x["mass_g"] for x in d), 150.0 + 156.0)

    def test_small_real_piece_keeps_measured_grams(self):
        d = run(["baked_potato", "baked_potato"], [8000, 300], [42.0, 10.4])
        self.assertEqual([x["source"] for x in d], ["area", "area"])
        self.assertEqual(d[1]["mass_g"], 10.4)
        self.assertIn("small", d[1]["reason"])

    def test_too_big_still_falls_back(self):
        d = run(["broccoli"], [90000], [900.0])
        self.assertEqual(d[0]["source"], "fallback")
        self.assertEqual(d[0]["mass_g"], 156.0 * 1.5)  # gentle: clamped to Large (1.5x), not Standard
        self.assertIn("Large", d[0]["reason"])

    def test_too_big_old_rule_gives_standard(self):
        d = run(["broccoli"], [90000], [900.0], gentle=False)
        self.assertEqual(d[0]["mass_g"], 156.0)

    def test_old_behaviour_when_off(self):
        d = run(["broccoli", "broccoli", "baked_potato"], [5000, 0, 300], [40.0, 0.0, 10.4], gentle=False)
        self.assertEqual([x["source"] for x in d], ["area", "fallback", "fallback"])
        self.assertEqual([x["mass_g"] for x in d], [40.0, 156.0, 315.0])

    def test_no_distance_falls_back(self):
        d = decide_masses(["broccoli"], [5000], [40.0], SERV, 50, (0.1, 5.0), distance_ok=False, gentle=True)
        self.assertEqual(d[0]["source"], "fallback")

    def test_no_distance_gives_one_serving_per_food(self):
        d = decide_masses(["broccoli", "broccoli", "broccoli", "red_meat"], [5000, 0, 3, 9000], [0, 0, 0, 0], SERV, 50,
                          (0.1, 5.0), distance_ok=False, gentle=True)
        self.assertEqual([x["source"] for x in d], ["fallback", "duplicate", "duplicate", "fallback"])
        self.assertEqual(sum(x["mass_g"] for x in d), 156.0 + 150.0)

    def test_no_distance_old_rule_serves_every_box(self):
        d = decide_masses(["broccoli", "broccoli"], [5000, 0], [0, 0], SERV, 50, (0.1, 5.0), distance_ok=False, gentle=False)
        self.assertEqual([x["mass_g"] for x in d], [156.0, 156.0])


if __name__ == "__main__":
    unittest.main()
