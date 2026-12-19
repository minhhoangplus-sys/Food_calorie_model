import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from camera_lens import focal_px_from_35mm, focal_px_long_side, lens_for_image, read_lens_mm_35  # noqa: E402
from volume_estimator import focal_px  # noqa: E402


def _jpeg(folder: Path, size=(40, 30), lens_mm_35=None) -> Path:
    path = folder / f"img_{size[0]}x{size[1]}_{lens_mm_35}.jpg"
    exif = Image.Exif()
    if lens_mm_35 is not None:
        exif.get_ifd(0x8769)[0xA405] = lens_mm_35  # FocalLengthIn35mmFilm
    Image.new("RGB", size).save(path, exif=exif)
    return path


class TestFocalMath(unittest.TestCase):
    def test_landscape_unchanged(self):
        # landscape photos (all Nutrition5k photos) keep the old value: FoV on the width
        self.assertAlmostEqual(focal_px_long_side(640, 480, 69.4), focal_px(640, 69.4), places=6)

    def test_portrait_same_as_landscape(self):
        # the portrait bug: 70 deg used to go on the short side (3072 px -> 2194 px)
        self.assertAlmostEqual(focal_px_long_side(3072, 4080, 70.0), focal_px(4080, 70.0), places=6)
        self.assertAlmostEqual(focal_px_long_side(3072, 4080, 70.0), 2913.5, places=0)

    def test_35mm_lens(self):
        # Redmi 14C, 27 mm equivalent, 3072x4080 -> ~3187 px (card test measured 3145-3213)
        self.assertAlmostEqual(focal_px_from_35mm(27, 3072, 4080), 3187, delta=1)

    def test_35mm_lens_scales_with_resize(self):
        # a resized (not cropped) photo keeps the same field of view
        full = focal_px_from_35mm(27, 3072, 4080)
        half = focal_px_from_35mm(27, 1536, 2040)
        self.assertAlmostEqual(half, full / 2, places=6)


class TestReadLens(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_35mm_tag(self):
        self.assertEqual(read_lens_mm_35(_jpeg(self.dir, lens_mm_35=27)), 27.0)

    def test_no_exif_gives_none(self):
        self.assertIsNone(read_lens_mm_35(_jpeg(self.dir)))

    def test_zero_tag_gives_none(self):
        self.assertIsNone(read_lens_mm_35(_jpeg(self.dir, lens_mm_35=0)))

    def test_unreadable_file_gives_none(self):
        bad = self.dir / "not_an_image.jpg"
        bad.write_text("hello")
        self.assertIsNone(read_lens_mm_35(bad))
        self.assertIsNone(read_lens_mm_35(self.dir / "missing.jpg"))


class TestLensForImage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_uses_exif_when_present(self):
        lens = lens_for_image(_jpeg(self.dir, (30, 40), 27), 30, 40, 70.0)
        self.assertEqual(lens["focal_source"], "exif")
        self.assertEqual(lens["lens_mm_35"], 27.0)
        self.assertAlmostEqual(lens["focal_px"], focal_px_from_35mm(27, 30, 40), places=6)

    def test_given_lens_beats_exif(self):
        # e.g. ICT's own camera screen sends the lens it reports
        lens = lens_for_image(_jpeg(self.dir, (30, 40), 27), 30, 40, 70.0, lens_mm_35=24)
        self.assertEqual(lens["focal_source"], "given")
        self.assertAlmostEqual(lens["focal_px"], focal_px_from_35mm(24, 30, 40), places=6)

    def test_assumed_when_no_exif(self):
        lens = lens_for_image(_jpeg(self.dir, (30, 40)), 30, 40, 70.0)
        self.assertEqual(lens["focal_source"], "assumed")
        self.assertIsNone(lens["lens_mm_35"])
        self.assertAlmostEqual(lens["focal_px"], focal_px_long_side(30, 40, 70.0), places=6)

    def test_exif_can_be_switched_off(self):
        lens = lens_for_image(_jpeg(self.dir, (30, 40), 27), 30, 40, 70.0, use_exif=False)
        self.assertEqual(lens["focal_source"], "assumed")


if __name__ == "__main__":
    unittest.main()
