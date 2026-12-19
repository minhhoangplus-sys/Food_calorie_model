"""Phone lens -> focal length in pixels (the number that turns pixels into cm).

Order used by predict.py:
  1. given  : lens passed in by the caller (e.g. ICT's own camera screen reports it)
  2. exif   : "FocalLengthIn35mmFilm" stored in the photo file by the phone
              (lost if the photo went through Messenger/Zalo or was re-saved)
  3. assumed: camera.fov_deg (70) across the LONG side of the photo.
              Old code put it on the width, which is the short side for portrait
              photos, so portrait areas came out ~1.8x too big.

A 35 mm-equivalent lens is defined on the 43.27 mm diagonal of a 36x24 mm frame, so
f_px = lens_mm * photo diagonal in px / 43.27. This works for any resize of the photo,
but not for a crop.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

FULL_FRAME_DIAGONAL_MM = math.hypot(36.0, 24.0)  # 43.27
_EXIF_IFD = 0x8769
_TAG_FOCAL_35MM = 0xA405


def focal_px_long_side(width: int, height: int, fov_deg: float) -> float:
    """Pinhole focal length with the field of view across the long side of the photo."""
    return (max(width, height) / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def focal_px_from_35mm(lens_mm_35: float, width: int, height: int) -> float:
    """Focal length in pixels from a 35 mm-equivalent lens (e.g. 27 mm)."""
    return float(lens_mm_35) * math.hypot(width, height) / FULL_FRAME_DIAGONAL_MM


def read_lens_mm_35(image_path: str | Path) -> float | None:
    """The phone's 35 mm-equivalent lens from the photo file, or None if it isn't there."""
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            value = im.getexif().get_ifd(_EXIF_IFD).get(_TAG_FOCAL_35MM)
        value = float(value) if value is not None else 0.0
    except Exception:  # missing file, not an image, broken EXIF: just "unknown"
        return None
    return value if value > 0 else None


def lens_for_image(
    image_path: str | Path,
    width: int,
    height: int,
    fov_deg: float,
    use_exif: bool = True,
    lens_mm_35: float | None = None,
) -> dict[str, Any]:
    """Pick the focal length for one photo: given lens, else EXIF, else assumed FoV on the long side."""
    if lens_mm_35 is not None and lens_mm_35 > 0:
        source, lens = "given", float(lens_mm_35)
    else:
        lens = read_lens_mm_35(image_path) if use_exif else None
        source = "exif" if lens is not None else "assumed"
    f_px = focal_px_from_35mm(lens, width, height) if lens is not None else focal_px_long_side(width, height, fov_deg)
    return {"focal_px": f_px, "focal_source": source, "lens_mm_35": lens}
