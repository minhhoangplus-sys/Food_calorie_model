"""Nutrition5k helpers: dish metadata parsing, ingredient -> our class mapping, true depth loading.

Nutrition5k dish CSV line:
    dish_id, total_kcal, total_mass, total_fat, total_carb, total_protein,
    then per ingredient: ingr_id, name, grams, kcal, fat, carb, protein
Raw overhead depth PNG: uint16, 1 m = 10,000 units, 0 = no reading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Intel RealSense D435 colour camera, horizontal FoV of the 640x480 N5k photos.
# The 69.4 deg spec is for the 16:9 frame; 640x480 is a 4:3 crop of it (sides cut, vertical kept), so the
# horizontal FoV shrinks to 2*atan(0.75*tan(34.7 deg)) = 54.9 deg -> f ~ 616 px at 640 wide (forum readings:
# 608-617 px). Until 2026-12-20 this was 69.4 (f 462 px), which made every N5k area 1.78x too big and every
# fitted g/cm2 1.78x too small (hidden on N5k because fit and scoring used the same wrong f).
N5K_FOV_DEG = math.degrees(2 * math.atan(0.75 * math.tan(math.radians(69.4 / 2))))  # 54.88

# Nutrition5k ingredient name -> our YOLO class name (28-class model).
INGR_TO_CLASS: dict[str, str] = {
    "avocado": "avocado",
    "bacon": "bacon", "turkey bacon": "bacon",
    "broccoli": "broccoli",
    "cabbage": "cabbage", "coleslaw": "cabbage",
    "carrot": "carrot", "baby carrots": "carrot",
    "chicken breast": "chicken_breast", "grilled chicken": "chicken_breast", "chicken": "chicken_breast",
    "chicken thighs": "chicken_thigh",
    "potato chips": "chips",
    "hash browns": "hash_brown",
    "mashed potatoes": "mashed_potatoes",
    "green beans": "green_beans",
    "white rice": "white_rice",
    "fried rice": "fried_rice",
    "cheese pizza": "pizza", "pizza": "pizza", "pepperoni pizza": "pizza",
    "pork": "pork_chop",
    "shrimp": "shrimp",
    "steak": "steak", "beef": "steak",
    "waffles": "waffle",
    "bread": "yeast_bread", "multigrain bread": "yeast_bread", "sourdough bread": "yeast_bread",
    "wheat bread": "yeast_bread", "toast": "yeast_bread",
    "pasta": "pasta", "spaghetti": "pasta", "noodles": "pasta",
    "roasted potatoes": "baked_potato", "potatoes": "baked_potato",
}

try:  # works both as `python pipeline/x.py` (pipeline/ on sys.path) and as a package import
    from remap_25 import load_mapping, remap_ingredient_map
except ImportError:  # pragma: no cover
    from .remap_25 import load_mapping, remap_ingredient_map

# Same map for the 25-class model (chicken_breast+chicken_thigh -> chicken; meat_loaf+pork_chop+steak -> red_meat).
INGR_TO_CLASS_25: dict[str, str] = remap_ingredient_map(INGR_TO_CLASS, load_mapping())


def ingredient_map_for(class_names) -> dict[str, str]:
    """25-class ingredient map when the model's class list has the merged 'chicken', else the 28-class map."""
    return INGR_TO_CLASS_25 if "chicken" in set(class_names) else INGR_TO_CLASS


@dataclass
class Dish:
    dish_id: str
    total_kcal: float
    total_mass: float
    ingredients: list[tuple[str, float, float]] = field(default_factory=list)  # (name, grams, kcal)


def parse_dish_line(line: str) -> Dish | None:
    p = [x.strip() for x in line.strip().split(",")]
    if len(p) < 13:
        return None
    try:
        d = Dish(p[0], float(p[1]), float(p[2]))
        for i in range(6, len(p) - 6, 7):
            d.ingredients.append((p[i + 1].lower(), float(p[i + 2]), float(p[i + 3])))
    except ValueError:
        return None
    return d


def class_grams(d: Dish, ingr_map: dict[str, str] | None = None) -> dict[str, float]:
    ingr_map = INGR_TO_CLASS if ingr_map is None else ingr_map
    out: dict[str, float] = {}
    for name, g, _ in d.ingredients:
        c = ingr_map.get(name)
        if c:
            out[c] = out.get(c, 0.0) + g
    return out


def mapped_fraction(d: Dish, ingr_map: dict[str, str] | None = None) -> float:
    return sum(class_grams(d, ingr_map).values()) / d.total_mass if d.total_mass > 0 else 0.0


def load_depth_cm(path: str | Path) -> np.ndarray:
    """Raw Nutrition5k depth -> float32 cm, with 0 (no reading) filled by the nearest valid pixel."""
    import cv2
    from scipy import ndimage

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    cm = raw.astype(np.float32) / 100.0
    invalid = raw == 0
    if invalid.any() and (~invalid).any():
        idx = ndimage.distance_transform_edt(invalid, return_distances=False, return_indices=True)
        cm = cm[tuple(idx)]
    return cm
