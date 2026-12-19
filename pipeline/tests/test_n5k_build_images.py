import sys
import tempfile
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from n5k_build_images import build_images  # noqa: E402


class TestBuildImages(unittest.TestCase):
    def test_copies_rgb_for_each_label_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for dish in ("dish_a", "dish_b"):
                (root / "dishes" / dish).mkdir(parents=True)
                (root / "dishes" / dish / "rgb.png").write_bytes(b"png-" + dish.encode())
            for split, dish in (("train", "dish_a"), ("test", "dish_b"), ("test", "dish_missing")):
                (root / "yolo" / split / "labels").mkdir(parents=True, exist_ok=True)
                (root / "yolo" / split / "labels" / f"{dish}.txt").write_text("0 0.5 0.5 0.1 0.1\n")

            done, missing = build_images(root)

            self.assertEqual(done, 2)
            self.assertEqual(missing, ["dish_missing"])
            self.assertEqual((root / "yolo" / "train" / "images" / "dish_a.png").read_bytes(), b"png-dish_a")
            self.assertEqual((root / "yolo" / "test" / "images" / "dish_b.png").read_bytes(), b"png-dish_b")
            # labels are never touched
            self.assertEqual((root / "yolo" / "train" / "labels" / "dish_a.txt").read_text(), "0 0.5 0.5 0.1 0.1\n")

            # second run skips existing images
            done2, _ = build_images(root)
            self.assertEqual(done2, 0)


if __name__ == "__main__":
    unittest.main()
