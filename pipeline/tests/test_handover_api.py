"""Step 7 handover: package import, camera distance override, the ICT self-check and the build manifest."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parents[1]
REPO = PIPELINE.parent
sys.path.insert(0, str(PIPELINE))
sys.path.insert(0, str(REPO / "handover"))

import predict  # noqa: E402
import test_handover as th  # noqa: E402  (pipeline/test_handover.py, the script ICT runs)


class TestPackageImport(unittest.TestCase):
    def test_lazy_modules_load_when_imported_as_package(self):
        # ICT's backend will do `from pipeline.predict import predict_meal` with only the package root on sys.path.
        code = (
            "import sys; sys.path = [p for p in sys.path if not p.rstrip('/').endswith('pipeline')]; "
            f"sys.path.insert(0, {str(REPO)!r}); "
            "import pipeline.predict as p; "
            "print(p._sibling('segmenter').Segmenter.__name__, p._sibling('depth_estimator').DepthEstimator.__name__)"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd="/", capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.split(), ["Segmenter", "DepthEstimator"])


class TestCameraDistance(unittest.TestCase):
    def test_fixed_from_config(self):
        self.assertEqual(predict.camera_distance({"distance_source": "fixed", "camera_distance_cm": 30}, None, None), 30.0)

    def test_override_wins(self):
        self.assertEqual(predict.camera_distance({"distance_source": "fixed", "camera_distance_cm": 30}, 35.8, None), 35.8)

    def test_depth_anything_uses_estimate(self):
        self.assertEqual(predict.camera_distance({"distance_source": "depth_anything"}, None, lambda: 41.0), 41.0)

    def test_bad_override_rejected(self):
        with self.assertRaises(ValueError):
            predict.camera_distance({"distance_source": "fixed", "camera_distance_cm": 30}, -5, None)

    def test_override_skips_depth(self):
        self.assertFalse(predict.needs_depth("area", "depth_anything", camera_distance_cm=30.0))
        self.assertTrue(predict.needs_depth("volume", "fixed", camera_distance_cm=30.0))


def _item(**kw):
    it = {"class_id": 4, "food_name": "broccoli", "bbox": [1.0, 2.0, 30.0, 40.0], "confidence": 0.9,
          "estimated_mass_g": 50.0, "portion_preset": "Standard", "kcal": 17.0, "volume_source": "area",
          "needs_review": False}
    it.update(kw)
    return it


def _result(items):
    return {"items": items, "total_calories": round(sum(i["kcal"] for i in items), 1), "needs_review": False,
            "review_reasons": [], "image_size": [640, 480], "mass_method": "area", "camera_distance_cm": 30.0,
            "timings_ms": {"total_ms": 100.0}}


class TestSchema(unittest.TestCase):
    def test_good_result_passes(self):
        self.assertEqual(th.check_schema(_result([_item()]), {"broccoli"}), [])

    def test_no_food_result_passes(self):
        r = {"items": [], "total_calories": 0.0, "needs_review": True, "review_reasons": ["no food found"],
             "image_size": [640, 480], "timings_ms": {"total_ms": 5.0}}
        self.assertEqual(th.check_schema(r, {"broccoli"}), [])

    def test_missing_and_wrong_fields_reported(self):
        bad = _item(confidence=1.7)
        del bad["kcal"]
        problems = th.check_schema({**_result([_item()]), "items": [bad]}, {"broccoli"})
        self.assertTrue(any("kcal" in p for p in problems))
        self.assertTrue(any("confidence" in p for p in problems))

    def test_unknown_food_and_wrong_total(self):
        r = _result([_item(food_name="sushi")])
        r["total_calories"] = 99.0
        problems = th.check_schema(r, {"broccoli"})
        self.assertTrue(any("sushi" in p for p in problems))
        self.assertTrue(any("total_calories" in p for p in problems))


class TestCompareExpected(unittest.TestCase):
    def test_same_passes_small_drift_passes(self):
        exp = _result([_item(), _item(food_name="carrot", kcal=20.0)])
        got = _result([_item(kcal=17.3), _item(food_name="carrot", kcal=20.2)])
        self.assertEqual(th.compare_expected(got, exp), [])

    def test_different_foods_or_kcal_fail(self):
        exp = _result([_item(), _item(food_name="carrot", kcal=20.0)])
        self.assertTrue(th.compare_expected(_result([_item()]), exp))
        self.assertTrue(th.compare_expected(_result([_item(kcal=30.0), _item(food_name="carrot", kcal=20.0)]), exp))


class TestFiles(unittest.TestCase):
    def test_runtime_files_exist_in_repo(self):
        self.assertEqual(th.check_files(REPO), [])

    def test_missing_file_reported(self):
        self.assertIn("models/mobile_sam.pt", th.check_files(Path("/nonexistent")))

    def test_config_paths_are_shipped(self):
        import yaml

        cfg = yaml.safe_load((PIPELINE / "pipeline_config.yaml").read_text(encoding="utf-8"))
        used = [cfg["models"][k] for k in ("yolo_weights", "model_meta", "sam_weights")]
        used += [cfg["data"]["nutrition_table"], cfg["data"]["density_calibration"], cfg["mass"]["area_calibration"]]
        for p in used:
            self.assertIn(p, th.RUNTIME_FILES)


class TestBuildManifest(unittest.TestCase):
    def test_no_private_or_unlicensed_files(self):
        import build_handover as bh

        for dst, src in bh.manifest(REPO):
            for bad in ("real_photo_index", "simplefood45", "fpb/", "drive-download", "AGENTS.md", "/tests/", "eval/"):
                self.assertNotIn(bad, str(src), (dst, src))
            self.assertTrue(Path(src).exists(), src)

    def test_all_runtime_files_in_manifest(self):
        import build_handover as bh

        dsts = {d for d, _ in bh.manifest(REPO)}
        for f in th.RUNTIME_FILES:
            self.assertIn(f, dsts)
        self.assertIn("pipeline/test_handover.py", dsts)


if __name__ == "__main__":
    unittest.main()
