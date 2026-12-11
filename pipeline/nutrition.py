"""Step 5 nutrition lookup: volume or grams -> kcal -> portion preset.

Reads a nutrition table: the flat 28-class format (data/nutrition_density_table.json, Step 3) or the nested
v2.0.0 25-class format ({"metadata", "id_to_class", "foods": {name: {..., "variants": {...}}}}); auto-detected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def portion_preset(mass_g: float, standard_serving_g: float) -> str:
    """Small below 0.8x the standard serving, Large above 1.2x, else Standard."""
    ratio = mass_g / standard_serving_g
    if ratio < 0.8:
        return "Small"
    if ratio <= 1.2:
        return "Standard"
    return "Large"


class NutritionTable:
    def __init__(self, path: str | Path, calibration_path: str | Path | None = None):
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        # v2.0.0 nests the foods under "foods"; the 28-class table is already name -> row.
        self.rows: dict[str, dict[str, Any]] = raw["foods"] if "foods" in raw and "metadata" in raw else raw
        self.by_id: dict[int, str] = {int(v["yolo_id"]): k for k, v in self.rows.items()}
        # Optional per-food factor for what a depth camera sees from above (e.g. air under broccoli florets).
        self.factors: dict[str, float] = {}
        if calibration_path and Path(calibration_path).exists():
            cal = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
            self.factors = {k: float(v["factor"]) for k, v in cal.items()}

    def variants(self, name: str) -> dict[str, dict[str, Any]]:
        """Per-variant values of a merged group (e.g. chicken -> chicken_breast, chicken_thigh); {} for plain foods."""
        return dict(self.rows[name].get("variants") or {})

    def variant_kcals(self, name: str, mass_g: float) -> list[dict[str, Any]]:
        """kcal of `mass_g` for each variant of a group, so the UI can let the user pick the exact cut."""
        return [
            {
                "variant": v,
                "kcal_per_100g": float(row["kcal_per_100g"]),
                "kcal": round(mass_g * float(row["kcal_per_100g"]) / 100.0, 1),
                "standard_serving_g": float(row["standard_serving_g"]),
                "density_g_per_cm3": float(row["density_g_per_cm3"]),
            }
            for v, row in self.variants(name).items()
        ]

    def effective_density(self, name: str) -> float:
        """Table density x calibration factor (1.0 when the food has no factor)."""
        return float(self.rows[name]["density_g_per_cm3"]) * self.factors.get(name, 1.0)

    def _kcal(self, name: str, mass_g: float) -> float:
        return mass_g * float(self.rows[name]["kcal_per_100g"]) / 100.0

    def from_volume(self, name: str, volume_cm3: float) -> dict[str, Any]:
        return self.from_mass(name, volume_cm3 * self.effective_density(name))

    def from_mass(self, name: str, mass: float) -> dict[str, Any]:
        row = self.rows[name]
        return {
            "estimated_mass_g": round(mass, 1),
            "portion_preset": portion_preset(mass, float(row["standard_serving_g"])),
            "kcal": round(self._kcal(name, mass), 1),
        }

    def standard_serving(self, name: str) -> dict[str, Any]:
        mass = float(self.rows[name]["standard_serving_g"])
        return {
            "estimated_mass_g": round(mass, 1),
            "portion_preset": "Standard",
            "kcal": round(self._kcal(name, mass), 1),
        }

    def mass_is_plausible(self, name: str, mass_g: float, ratio_ok: tuple[float, float]) -> bool:
        ratio = mass_g / float(self.rows[name]["standard_serving_g"])
        return ratio_ok[0] <= ratio <= ratio_ok[1]
