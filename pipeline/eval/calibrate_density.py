"""Fit per-food density factors on Nutrition5k TRAIN plates (true sensor depth, one food, detected).

factor = median(weighed grams / estimated grams). Foods with fewer than --min-n plates get no factor.

    python pipeline/eval/calibrate_density.py --csv reports/step5_n5k_dishes_<tag>.csv [--min-n 8] [--config ...]   # output path comes from the config
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from config_utils import load_config, paths_from_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def fit_factors(pairs: list[tuple[str, float, float]], min_n: int = 8) -> dict[str, dict]:
    """pairs = (food, estimated_g, true_g); estimates of 0 g are skipped."""
    by: dict[str, list[float]] = {}
    for food, est, true in pairs:
        if est > 0 and true > 0:
            by.setdefault(food, []).append(true / est)
    return {k: {"factor": round(float(np.median(v)), 3), "n": len(v)} for k, v in sorted(by.items()) if len(v) >= min_n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-n", type=int, default=8)
    ap.add_argument("--csv", required=True, help="per-dish CSV from eval_nutrition5k.py, run with the SAME config")
    ap.add_argument("--config", default=None, help="pipeline config (default: 25 classes)")
    args = ap.parse_args()
    pairs = []
    for r in csv.DictReader((REPO / args.csv).open()):
        foods = r["true_classes"].split("|")
        if r["split"] == "train" and len(foods) == 1 and foods[0] in (r.get("det_classes") or "").split("|"):
            pairs.append((foods[0], float(r["truedepth_est_g"]), float(r["truedepth_true_g"])))
    factors = fit_factors(pairs, args.min_n)
    out = paths_from_config(load_config(args.config))["density_calibration"]
    out.write_text(json.dumps(factors, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(factors, indent=2), f"\nsaved {out}")


if __name__ == "__main__":
    main()
