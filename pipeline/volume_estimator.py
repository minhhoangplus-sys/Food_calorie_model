"""Step 5 geometry: turn a metric depth map and one food mask into a volume in cm3.

Pure NumPy, no models. Every function takes depth in centimetres
(bigger value = farther from the camera).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def focal_px(image_width: int, fov_deg: float) -> float:
    """Focal length in pixels for a pinhole camera: f = (W / 2) / tan(FoV / 2)."""
    return (image_width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def plate_level(
    depth_cm: np.ndarray,
    box: Sequence[float],
    all_masks: Sequence[np.ndarray],
    ring_px: int,
) -> float:
    """Median depth of a ring just outside the box, ignoring every food mask.

    The ring is the box grown by ring_px on each side, minus the box itself.
    Pixels that belong to any detected food are left out so a neighbouring dish
    doesn't lift the plate level. Falls back to the ring with food included,
    then to the deepest 10% inside the box, if nothing is left.
    """
    h, w = depth_cm.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    ox1, oy1 = max(0, x1 - ring_px), max(0, y1 - ring_px)
    ox2, oy2 = min(w, x2 + ring_px), min(h, y2 + ring_px)

    ring = np.zeros((h, w), dtype=bool)
    ring[oy1:oy2, ox1:ox2] = True
    ring[y1:y2, x1:x2] = False

    food = np.zeros((h, w), dtype=bool)
    for m in all_masks:
        food |= m

    clean = ring & ~food
    if clean.any():
        return float(np.median(depth_cm[clean]))
    if ring.any():
        return float(np.median(depth_cm[ring]))
    inside = depth_cm[y1:y2, x1:x2]
    return float(np.percentile(inside, 90)) if inside.size else float(np.median(depth_cm))


def height_map(depth_cm: np.ndarray, z_plate: float, h_max_cm: float) -> np.ndarray:
    """Height above the plate for every pixel, clipped to [0, h_max_cm]."""
    return np.clip(z_plate - depth_cm, 0.0, h_max_cm)


def volume_cm3(
    depth_cm: np.ndarray,
    mask: np.ndarray,
    z_plate: float,
    f_px: float,
    h_min_cm: float,
    h_max_cm: float,
) -> tuple[float, int]:
    """Sum of pixel area x height over mask pixels that rise at least h_min_cm.

    Each pixel covers (Z / f)^2 cm2 at its own distance Z, which is what makes the
    result independent of how far away the camera was.
    Returns (volume in cm3, number of pixels that counted).
    """
    heights = height_map(depth_cm, z_plate, h_max_cm)
    keep = mask & (heights > h_min_cm)
    kept = int(keep.sum())
    if kept == 0:
        return 0.0, 0
    z = depth_cm[keep].astype(np.float64)
    area = (z / f_px) ** 2
    return float((area * heights[keep]).sum()), kept


def real_width_cm(box: Sequence[float], z_cm: float, f_px: float) -> float:
    """Real-world width of a box at distance z_cm: pixels x Z / f."""
    return (float(box[2]) - float(box[0])) * z_cm / f_px


def estimate_item(
    depth_cm: np.ndarray,
    mask: np.ndarray,
    box: Sequence[float],
    all_masks: Sequence[np.ndarray],
    f_px: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Volume for one detected food, plus the size check.

    Returns volume_cm3, volume_source ("depth" or "fallback"), fallback_reason,
    mask_area_px, kept_px, plate_cm, real_width_cm.
    The mass-ratio check needs the nutrition table, so predict.py does it afterwards.
    """
    z_plate = plate_level(depth_cm, box, all_masks, int(cfg["ring_px"]))
    vol, kept = volume_cm3(
        depth_cm, mask, z_plate, f_px, float(cfg["h_min_cm"]), float(cfg["h_max_cm"])
    )
    width = real_width_cm(box, z_plate, f_px)
    lo, hi = cfg["width_ok_cm"]

    reason = None
    if not (lo <= width <= hi):
        reason = f"real width {width:.1f} cm outside {lo}-{hi} cm"
    elif kept < int(cfg["min_kept_px"]):
        reason = f"only {kept} pixels rise above the plate"

    return {
        "volume_cm3": round(vol, 1),
        "volume_source": "fallback" if reason else "depth",
        "fallback_reason": reason,
        "mask_area_px": int(mask.sum()),
        "kept_px": kept,
        "plate_cm": round(z_plate, 2),
        "real_width_cm": round(width, 1),
    }
