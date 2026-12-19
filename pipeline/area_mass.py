"""Step 5 grams from the food's outline area: grams = area (cm2) x grams-per-cm2 of that food.

Why area and not depth volume: on Nutrition5k test plates, area x grams-per-cm2 was 15% off (median),
true-sensor depth volume 33%, Depth Anything volume 84%. Thin foods (pizza, bacon) have heights of ~1 cm,
so a few mm of depth error is a large share of the volume; area avoids that.

Pixels -> cm needs one number per photo, the camera distance:
    cm per pixel = distance / focal length in pixels.
Depth Anything's plate distance is too far by a fairly steady ratio (median 2.3x on Nutrition5k train),
so distance = Depth Anything plate distance / da_distance_ratio.

grams-per-cm2 is fitted on Nutrition5k TRAIN plates (pipeline/eval/fit_area.py). Foods without enough train
plates use table density x a default thickness (the median thickness the fitted foods imply).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def cm_per_px(distance_cm: float, f_px: float) -> float:
    """Size of one pixel on a surface `distance_cm` away (pinhole camera)."""
    return distance_cm / f_px


def area_cm2(mask: np.ndarray, cm_px: float) -> float:
    return float(mask.sum()) * cm_px**2


def fit_g_per_cm2(pairs: Iterable[tuple[str, float, float]], min_n: int = 8) -> dict[str, dict[str, Any]]:
    """pairs = (food, area_cm2, true_g). Median of true_g / area per food; zero area or grams skipped."""
    by: dict[str, list[float]] = {}
    for food, a, g in pairs:
        if a > 0 and g > 0:
            by.setdefault(food, []).append(g / a)
    return {k: {"g_per_cm2": round(float(np.median(v)), 4), "n": len(v)} for k, v in sorted(by.items()) if len(v) >= min_n}


def fit_area_calibration(
    pairs: Iterable[tuple[str, float, float]],
    da_ratios: Iterable[float],
    table_rows: dict[str, dict[str, Any]],
    min_n: int = 8,
) -> dict[str, Any]:
    foods = fit_g_per_cm2(pairs, min_n)
    thick = [v["g_per_cm2"] / float(table_rows[k]["density_g_per_cm3"]) for k, v in foods.items()]
    r = [x for x in da_ratios if np.isfinite(x) and x > 0]
    return {
        "foods": foods,
        "default_thickness_cm": round(float(np.median(thick)), 3) if thick else 1.5,
        "da_distance_ratio": round(float(np.median(r)), 3) if r else 1.0,
    }


class AreaModel:
    def __init__(self, path: str | Path, table_rows: dict[str, dict[str, Any]]):
        cal = json.loads(Path(path).read_text(encoding="utf-8"))
        self.rows = table_rows
        self.foods = {k: float(v["g_per_cm2"]) for k, v in cal["foods"].items()}
        self.default_thickness_cm = float(cal["default_thickness_cm"])
        self.da_distance_ratio = float(cal["da_distance_ratio"])

    def source(self, name: str) -> str:
        return "fitted" if name in self.foods else "thickness"

    def g_per_cm2(self, name: str) -> float:
        if name in self.foods:
            return self.foods[name]
        return float(self.rows[name]["density_g_per_cm3"]) * self.default_thickness_cm

    def grams(self, name: str, area: float) -> float:
        return area * self.g_per_cm2(name)

    def true_distance_cm(self, da_distance_cm: float) -> float:
        return da_distance_cm / self.da_distance_ratio
