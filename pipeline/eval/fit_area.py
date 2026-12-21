"""Fit the area method on Nutrition5k TRAIN plates only -> data/area_calibration.json.

    grams-per-cm2 per food = median(weighed grams / mask area in cm2), using the TRUE camera distance
    da_distance_ratio      = median(Depth Anything plate distance / true plate distance)

Only plates where YOLO boxed every true food are used, so a missed food doesn't pull a value down.

    python pipeline/eval/fit_area.py --csv reports/step5_n5k_dishes_area25clean_pre.csv [--min-n 8] [--config pipeline/configs/pipeline_config_25_clean.yaml]

The nutrition table and the output file come from the config (default pipeline_config.yaml = 25 classes).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from area_mass import fit_area_calibration  # noqa: E402
from config_utils import load_config, paths_from_config  # noqa: E402
from eval_nutrition5k import det_recall, unpack  # noqa: E402
from n5k_data import N5K_FOV_DEG  # noqa: E402
from nutrition import NutritionTable  # noqa: E402
from volume_estimator import focal_px  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def pairs_from_rows(rows: list[dict]) -> tuple[list[tuple[str, float, float]], list[float]]:
    """(food, area_cm2, true_g) for every food on train plates where every food was boxed, and the DA ratios."""
    pairs, ratios = [], []
    for r in rows:
        if r["split"] != "train" or det_recall(r["true_classes"], r.get("det_classes") or "") != 1:
            continue
        z = float(r["true_plate_cm"])
        if not math.isfinite(z) or z <= 0:
            continue
        cmpx = z / focal_px(int(float(r["img_w"])), N5K_FOV_DEG)
        px = unpack(r["area_px"])
        for food, g in unpack(r["true_g_by_class"]).items():
            pairs.append((food, px.get(food, 0.0) * cmpx**2, g))
        ratios.append(float(r["da_ratio"]))
    return pairs, ratios


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="per-dish CSV from eval_nutrition5k.py, run with the SAME config")
    ap.add_argument("--min-n", type=int, default=8)
    ap.add_argument("--config", default=None, help="pipeline config (default: 25 classes)")
    ap.add_argument("--out", default=None, help="output JSON (default: area_calibration from the config)")
    a = ap.parse_args()
    paths = paths_from_config(load_config(a.config))
    rows = list(csv.DictReader((REPO / a.csv).open()))
    table = NutritionTable(paths["nutrition_table"]).rows
    pairs, ratios = pairs_from_rows(rows)
    cal = fit_area_calibration(pairs, ratios, table, a.min_n)
    cal["fitted_on"] = f"Nutrition5k train, every food boxed: {len(ratios)} plates, {len(pairs)} food portions ({a.csv})"
    out = REPO / a.out if a.out else paths["area_calibration"]
    out.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cal, indent=2), f"\nsaved {out}")


if __name__ == "__main__":
    main()
