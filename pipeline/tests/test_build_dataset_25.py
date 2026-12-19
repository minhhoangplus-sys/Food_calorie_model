import sys
import tempfile
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from build_dataset_25 import link_file, remap_split, val_list_28c  # noqa: E402
from remap_25 import DEFAULT_MAPPING_CSV, load_mapping  # noqa: E402


class TestBuild(unittest.TestCase):
    def test_remap_split_links_images_drops_and_counts(self):
        m = load_mapping(DEFAULT_MAPPING_CSV)
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "src", Path(td) / "dst"
            (src / "images" / "val").mkdir(parents=True)
            (src / "labels" / "val").mkdir(parents=True)
            for stem, lab in (("a", "10 .5 .5 .1 .1\n24 .2 .2 .1 .1\n"), ("b", "8 .5 .5 .1 .1\n"), ("drop", "0 .5 .5 .1 .1\n")):
                (src / "images" / "val" / f"{stem}.jpg").write_bytes(b"img")
                (src / "labels" / "val" / f"{stem}.txt").write_text(lab)
            stats = remap_split(src, dst, "val", m, drop={"drop.jpg"}, img_ext=".jpg")
            self.assertEqual((stats["images"], stats["boxes"]), (2, 3))
            self.assertEqual(stats["class_images"][8], 2)   # a and b both have chicken
            self.assertEqual(stats["class_boxes"][8], 2)
            self.assertEqual(stats["class_boxes"][20], 1)
            self.assertFalse((dst / "images" / "val" / "drop.jpg").exists())
            self.assertFalse((dst / "labels" / "val" / "drop.txt").exists())
            self.assertEqual((dst / "labels" / "val" / "a.txt").read_text(), "8 .5 .5 .1 .1\n20 .2 .2 .1 .1\n")
            self.assertEqual((dst / "images" / "val" / "a.jpg").read_bytes(), b"img")
            # source untouched
            self.assertEqual((src / "labels" / "val" / "a.txt").read_text(), "10 .5 .5 .1 .1\n24 .2 .2 .1 .1\n")

    def test_val_list_28c_drops_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td)
            (src / "images" / "val").mkdir(parents=True)
            for n in ("a.jpg", "b.jpg", "x.jpg"):
                (src / "images" / "val" / n).write_bytes(b"i")
            lst = val_list_28c(src, drop={"x.jpg"})
            self.assertEqual([p.name for p in lst], ["a.jpg", "b.jpg"])

    def test_link_file_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "sub" / "b"
            a.write_bytes(b"x")
            link_file(a, b)
            link_file(a, b)
            self.assertEqual(b.read_bytes(), b"x")


if __name__ == "__main__":
    unittest.main()
