import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from predict import review_flags  # noqa: E402


def item(source="area", reason=None):
    return {"volume_source": source, "fallback_reason": reason}


class TestReviewFlags(unittest.TestCase):
    def test_normal_meal_not_flagged(self):
        items, meal = review_flags([item(), item()], 36.0, (18.0, 75.0))
        self.assertEqual([i["needs_review"] for i in items], [False, False])
        self.assertFalse(meal["needs_review"])
        self.assertEqual(meal["review_reasons"], [])

    def test_fallback_flagged(self):
        items, meal = review_flags([item("fallback", "mask too small (3 px)"), item()], 36.0, (18.0, 75.0))
        self.assertTrue(items[0]["needs_review"])
        self.assertFalse(items[1]["needs_review"])
        self.assertTrue(meal["needs_review"])

    def test_small_portion_flagged(self):
        items, _ = review_flags([item("area", "small portion kept (10.4 g < 0.1x serving)")], 36.0, (18.0, 75.0))
        self.assertTrue(items[0]["needs_review"])

    def test_duplicate_not_flagged(self):
        items, meal = review_flags([item("duplicate", "mask too small (0 px), food already counted"), item()], 36.0, (18.0, 75.0))
        self.assertFalse(items[0]["needs_review"])
        self.assertFalse(meal["needs_review"])

    def test_odd_distance_flags_every_item(self):
        items, meal = review_flags([item(), item()], 90.0, (18.0, 75.0))
        self.assertTrue(all(i["needs_review"] for i in items))
        self.assertTrue(any("distance" in r for r in meal["review_reasons"]))

    def test_duplicate_not_flagged_even_with_odd_distance(self):
        items, meal = review_flags([item("duplicate", "mask too small (0 px), food already counted"), item()], 90.0, (18.0, 75.0))
        self.assertFalse(items[0]["needs_review"])
        self.assertTrue(items[1]["needs_review"])
        self.assertTrue(meal["needs_review"])

    def test_guessed_grams_per_cm2_flagged(self):
        it = item(); it["g_per_cm2_source"] = "thickness"; it["food_name"] = "cheese_burger"
        items, meal = review_flags([it], 36.0, (18.0, 75.0))
        self.assertTrue(items[0]["needs_review"])
        self.assertTrue(any("cheese_burger" in r and "guess" in r for r in meal["review_reasons"]))

    def test_fitted_grams_per_cm2_not_flagged(self):
        it = item(); it["g_per_cm2_source"] = "fitted"
        items, _ = review_flags([it], 36.0, (18.0, 75.0))
        self.assertFalse(items[0]["needs_review"])

    # --- low YOLO confidence -> please confirm the food name (Phase 3, cutoff chosen on VFN val + N5k holdout)
    def test_low_confidence_flagged(self):
        it = item(); it["confidence"] = 0.30; it["food_name"] = "carrot"
        items, meal = review_flags([it], 36.0, (18.0, 75.0), review_conf=0.6)
        self.assertTrue(items[0]["needs_review"])
        self.assertTrue(meal["needs_review"])
        self.assertTrue(any("carrot" in r and "low confidence" in r for r in meal["review_reasons"]))

    def test_high_confidence_not_flagged(self):
        it = item(); it["confidence"] = 0.93
        items, meal = review_flags([it], 36.0, (18.0, 75.0), review_conf=0.6)
        self.assertFalse(items[0]["needs_review"])
        self.assertFalse(meal["needs_review"])

    def test_confidence_at_cutoff_not_flagged(self):
        it = item(); it["confidence"] = 0.6
        items, _ = review_flags([it], 36.0, (18.0, 75.0), review_conf=0.6)
        self.assertFalse(items[0]["needs_review"])

    def test_only_low_confidence_item_flagged(self):
        a = item(); a["confidence"] = 0.92
        b = item(); b["confidence"] = 0.30
        items, _ = review_flags([a, b], 36.0, (18.0, 75.0), review_conf=0.6)
        self.assertEqual([i["needs_review"] for i in items], [False, True])

    def test_low_confidence_duplicate_not_flagged(self):
        d = item("duplicate", "mask too small (0 px), food already counted"); d["confidence"] = 0.2
        items, meal = review_flags([d], 36.0, (18.0, 75.0), review_conf=0.6)
        self.assertFalse(items[0]["needs_review"])
        self.assertFalse(meal["needs_review"])

    def test_low_confidence_off_by_default(self):
        it = item(); it["confidence"] = 0.2
        items, _ = review_flags([it], 36.0, (18.0, 75.0))
        self.assertFalse(items[0]["needs_review"])

    def test_low_confidence_and_fallback_both_reasons(self):
        it = item("fallback", "mask too small (3 px)"); it["confidence"] = 0.2; it["food_name"] = "pasta"
        items, meal = review_flags([it], 36.0, (18.0, 75.0), review_conf=0.6)
        self.assertTrue(items[0]["needs_review"])
        self.assertEqual(len(meal["review_reasons"]), 2)

    def test_no_items(self):
        items, meal = review_flags([], 36.0, (18.0, 75.0))
        self.assertEqual(items, [])
        self.assertFalse(meal["needs_review"])


if __name__ == "__main__":
    unittest.main()
