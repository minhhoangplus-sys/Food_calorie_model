import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from n5k_apply_review import to_yolo_lines  # noqa: E402


class TestReview(unittest.TestCase):
    def test_box_to_yolo_line(self):
        lines = to_yolo_lines([{"cls": "pizza", "box": [64, 48, 192, 144]}], 640, 480, {"pizza": 21})
        self.assertEqual(lines, ["21 0.200000 0.200000 0.200000 0.200000"])

    def test_box_clipped_to_image(self):
        lines = to_yolo_lines([{"cls": "pizza", "box": [-10, 0, 650, 480]}], 640, 480, {"pizza": 21})
        self.assertEqual(lines, ["21 0.500000 0.500000 1.000000 1.000000"])


if __name__ == "__main__":
    unittest.main()
