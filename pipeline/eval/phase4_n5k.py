"""Phase 4: score the FROZEN app once on the 49 Nutrition5k TEST plates (weighed grams).

The app is used exactly as shipped (pipeline/pipeline_config.yaml: 25-class clean YOLO, MobileSAM, area method with
the lens-fixed grams-per-cm2, gentle fallback, review flags). Only the two camera facts of this lab camera are given,
the same way a phone gives its EXIF lens and the user holds the phone at ~30 cm:
    lens     : Nutrition5k RealSense colour, 640x480 -> N5K_FOV_DEG (54.9 deg)
    distance : the lab stand height, fixed for every plate = STAND_CM, the median true plate distance of the
               270 TRAIN plates (35.75 cm, middle half 35.5-36.0 cm), frozen before the test run.

Rows per plate:
    app  : the app as shipped, fixed distance STAND_CM           <- the Phase 4 result
    tdist: same, but the plate's own true distance (depth sensor) <- best case for the area method
    da   : same, but Depth Anything distance (old app option)     <- comparison only

    python pipeline/eval/phase4_n5k.py --split train   # dry run, can be repeated
    python pipeline/eval/phase4_n5k.py --split test    # ONCE: refuses to run again if its CSV exists

Writes reports/phase4_n5k_<split>.csv and reports/phase4_n5k_<split>.md.
"""

from __future__ import annotations

import argparse
import copy
import csv
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from n5k_data import N5K_FOV_DEG, class_grams, ingredient_map_for, load_depth_cm, parse_dish_line  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "nutrition5k"
STAND_CM = 35.8  # median true plate distance on the 270 N5k TRAIN plates (frozen 2026-12-21, before the test run)
WAYS = ("app", "tdist", "da")  # never "true": true_g / true_kcal are the weighed truth
TRUTH_KEYS = {"true_g", "true_kcal", "true_foods", "true_dist_cm"}


def plate_grams(items: list[dict[str, Any]], truth: dict[str, float]) -> tuple[float, float]:
    """(grams the app gave to the plate's true foods, share of true foods the app named)."""
    by_name: dict[str, float] = {}
    for it in items:
        by_name[it["food_name"]] = by_name.get(it["food_name"], 0.0) + float(it["estimated_mass_g"])
    est = sum(by_name.get(c, 0.0) for c in truth)
    found = sum(1 for c in truth if c in by_name) / len(truth) if truth else float("nan")
    return est, found


def error_summary(est: list[float], true: list[float]) -> dict[str, float]:
    e, t = np.asarray(est, float), np.asarray(true, float)
    pct = (e - t) / t * 100
    return {"n": len(t), "median_abs_pct": float(np.median(np.abs(pct))), "median_signed_pct": float(np.median(pct)),
            "within25_pct": float(np.mean(np.abs(pct) <= 25) * 100), "mae": float(np.mean(np.abs(e - t)))}


def scored(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Plates with 0 g of our 25 foods can't get a % error; they are left out of the scores."""
    return [r for r in rows if float(r["true_g"]) > 0]


def guard_once(split: str, out_csv: Path) -> None:
    """The test split is scored exactly once (AGENTS.md: no tuning on test)."""
    if split == "test" and out_csv.exists():
        raise SystemExit(f"{out_csv} exists: the test plates were already scored once. Not running again.")


def run(split: str, out_csv: Path) -> list[dict[str, Any]]:
    from predict import MealPredictor
    from segmenter import box_masks
    from volume_estimator import plate_level

    dishes = {}
    for cafe in ("cafe1", "cafe2"):
        for line in (DATA / "metadata" / f"dish_metadata_{cafe}.csv").read_text(encoding="utf-8").splitlines():
            d = parse_dish_line(line)
            if d:
                dishes[d.dish_id] = d
    sel = [r for r in csv.DictReader((DATA / "selected.csv").open()) if r["split"] == split]

    mp = MealPredictor()  # the frozen app config
    base = copy.deepcopy(mp.cfg)
    base["camera"]["fov_deg"] = N5K_FOV_DEG  # lab camera lens (N5k PNGs have no EXIF)
    ingr_map = ingredient_map_for(mp.table.rows)
    ring = int(base["volume"]["ring_px"])

    def predict(img: Path, source: str, dist: float | None = None) -> dict[str, Any]:
        mp.cfg = copy.deepcopy(base)
        mp.cfg["camera"]["distance_source"] = source
        if dist is not None:
            mp.cfg["camera"]["camera_distance_cm"] = dist
        return mp.predict(img)

    rows, t0 = [], time.time()
    for n, s in enumerate(sel, 1):
        d = dishes[s["dish_id"]]
        img = DATA / "dishes" / d.dish_id / "rgb.png"
        truth = class_grams(d, ingr_map)
        row: dict[str, Any] = {"dish_id": d.dish_id, "split": split, "true_g": round(sum(truth.values()), 1),
                               "true_kcal": round(d.total_kcal, 1), "true_foods": "|".join(sorted(truth))}
        out = {"app": predict(img, "fixed", STAND_CM)}
        boxes = [it["bbox"] for it in out["app"]["items"]]
        true_dist = float("nan")
        if boxes:
            w, h = out["app"]["image_size"]
            depth = load_depth_cm(img.parent / "depth_raw.png")
            if depth.shape != (h, w):
                import cv2

                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            bm = box_masks(boxes, w, h)
            true_dist = float(np.median([plate_level(depth, b, bm, ring) for b in boxes]))
        out["tdist"] = predict(img, "fixed", true_dist) if np.isfinite(true_dist) else out["app"]
        out["da"] = predict(img, "depth_anything")
        row["true_dist_cm"] = round(true_dist, 2)
        for way, o in out.items():
            est, found = plate_grams(o["items"], truth)
            row[f"{way}_g"] = round(est, 1)
            row[f"{way}_kcal"] = round(float(o["total_calories"]), 1)
            row[f"{way}_found"] = round(found, 3)
            row[f"{way}_dist_cm"] = round(float(o.get("camera_distance_cm", float("nan"))), 2)
        app = out["app"]
        row["app_items"] = ";".join(f"{it['food_name']}:{it['volume_source']}:{it['estimated_mass_g']:.0f}g:"
                                    f"{it['confidence']:.2f}" for it in app["items"])
        row["app_n_items"] = sum(it["volume_source"] != "duplicate" for it in app["items"])
        row["app_n_fallback"] = sum(it["volume_source"] == "fallback" for it in app["items"])
        row["app_needs_review"] = int(bool(app.get("needs_review")))
        row["app_reasons"] = " | ".join(app.get("review_reasons", []))
        per_food: dict[str, float] = {}
        for it in app["items"]:
            per_food[it["food_name"]] = per_food.get(it["food_name"], 0.0) + float(it["estimated_mass_g"])
        row["food_true_vs_app"] = "|".join(f"{c}:{truth[c]:.1f}:{per_food.get(c, 0.0):.1f}" for c in sorted(truth))
        rows.append(row)
        if n % 25 == 0:
            print(f"{n}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    with out_csv.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return rows


def report(all_rows: list[dict[str, Any]], split: str) -> str:
    rows = scored(all_rows)
    f = lambda r, k: float(r[k])  # noqa: E731
    tg = [f(r, "true_g") for r in rows]
    tk = [f(r, "true_kcal") for r in rows]
    full = [r for r in rows if f(r, "app_found") == 1]
    label = {"app": f"**App as shipped** (fixed {STAND_CM} cm stand height)",
             "tdist": "Best case: each plate's true distance (depth sensor)",
             "da": "Comparison: Depth Anything distance (old option)"}
    L = [f"# Phase 4 — frozen app on Nutrition5k {split.upper()} plates ({len(rows)} scored of {len(all_rows)})", "",
         f"{len(all_rows) - len(rows)} plate(s) left out: 0 g of foods in our 25 classes (no % error possible).", "",
         "Truth = weighed grams of the plate's foods that map to our 25 classes; kcal truth = the dish total "
         "(includes the ≤10% unmapped ingredients). Foods the app missed count as 0 g; foods it added that are not "
         "on the plate don't count for grams but do count for kcal.", "",
         "## Grams per plate", "", "| Distance | Plates | Median error | Median signed | Within ±25% | Mean abs error | kcal MAE |",
         "|---|---|---|---|---|---|---|"]
    for way in WAYS:
        s = error_summary([f(r, f"{way}_g") for r in rows], tg)
        kmae = float(np.mean(np.abs(np.array([f(r, f"{way}_kcal") for r in rows]) - np.array(tk))))
        L.append(f"| {label[way]} | {s['n']} | {s['median_abs_pct']:.0f}% | {s['median_signed_pct']:+.0f}% | "
                 f"{s['within25_pct']:.0f}% | {s['mae']:.0f} g | {kmae:.0f} kcal |")
    if full:
        s = error_summary([f(r, "app_g") for r in full], [f(r, "true_g") for r in full])
        L += ["", f"Only plates where the app named every true food ({len(full)}): median error "
                  f"{s['median_abs_pct']:.0f}%, within ±25% {s['within25_pct']:.0f}%."]
    items = sum(f(r, "app_n_items") for r in rows)
    flagged = [r for r in rows if r["app_needs_review"] == "1" or r["app_needs_review"] == 1]
    unflag = [r for r in rows if r not in flagged]
    kerr = lambda rs: float(np.mean([abs(f(r, "app_kcal") - f(r, "true_kcal")) for r in rs])) if rs else float("nan")  # noqa: E731
    L += ["", "## App details", "",
          f"- Mean true plate: {np.mean(tg):.0f} g, {np.mean(tk):.0f} kcal. Stand height used {STAND_CM} cm; true "
          f"distances median {np.nanmedian([f(r, 'true_dist_cm') for r in rows]):.1f} cm.",
          f"- True foods named by the app: {np.mean([f(r, 'app_found') for r in rows]) * 100:.0f}%; every food named on "
          f"{len(full)}/{len(rows)} plates.",
          f"- Fallback (standard serving): {sum(f(r, 'app_n_fallback') for r in rows):.0f} of {items:.0f} food items.",
          f"- 'Please check' flag on {len(flagged)}/{len(rows)} plates: kcal MAE flagged {kerr(flagged):.0f} vs "
          f"not flagged {kerr(unflag):.0f}."]
    per: dict[str, list[float]] = {}
    for r in rows:
        for x in r["food_true_vs_app"].split("|"):
            c, t, e = x.split(":")
            per.setdefault(c, []).append((float(e) - float(t)) / float(t) * 100)
    L += ["", "## Per food (app), median signed gram error", "", "| Food | Portions | Median signed | Missed (0 g) |",
          "|---|---|---|---|"]
    for c, v in sorted(per.items(), key=lambda kv: -len(kv[1])):
        L.append(f"| {c} | {len(v)} | {st.median(v):+.0f}% | {sum(x <= -99.9 for x in v)} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    a = ap.parse_args()
    out_csv = REPO / "reports" / f"phase4_n5k_{a.split}.csv"
    guard_once(a.split, out_csv)
    rows = run(a.split, out_csv)
    md = report([{k: str(v) for k, v in r.items()} for r in rows], a.split)
    (REPO / "reports" / f"phase4_n5k_{a.split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
