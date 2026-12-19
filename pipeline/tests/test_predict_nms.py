import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from predict import yolo_kwargs  # noqa: E402


class TestYoloKwargs(unittest.TestCase):
    def test_default_is_off(self):
        kw = yolo_kwargs({"nms_iou": 0.7, "imgsz": 640}, 0.15)
        self.assertEqual(kw, {"conf": 0.15, "iou": 0.7, "imgsz": 640, "agnostic_nms": False, "verbose": False})

    def test_switch_on(self):
        kw = yolo_kwargs({"nms_iou": 0.7, "imgsz": 640, "agnostic_nms": True}, 0.25)
        self.assertTrue(kw["agnostic_nms"])
        self.assertEqual(kw["conf"], 0.25)

    def test_null_means_off(self):
        self.assertFalse(yolo_kwargs({"nms_iou": 0.7, "imgsz": 640, "agnostic_nms": None}, 0.15)["agnostic_nms"])


if __name__ == "__main__":
    unittest.main()
