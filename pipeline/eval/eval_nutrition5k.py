"""Step 5 on Nutrition5k: how wrong are our grams / kcal on real weighed plates?

For each downloaded overhead dish, grams per class are computed three ways:
    truedepth : our volume code fed the RealSense depth (tests mask + formula + density)
    da_A      : Depth Anything rescaled so the plate sits at A cm, A = 30..45
    pipeline  : predict() as shipped, area method (pipeline_*) and old volume method (pipeline_vol_*)
    area_px   : mask pixels per class, so pipeline/eval/fit_area.py can fit grams-per-cm2 on train plates
The anchor A is chosen on the official train split; the test split is scored once.

    python pipeline/eval/eval_nutrition5k.py            # run + summarise
    python pipeline/eval/eval_nutrition5k.py --summary  # summarise an existing CSV

--config picks the setup (default pipeline_config.yaml = 25 classes; pipeline_config_28.yaml = old 28 classes).
--no-summary skips the report (a first run before the area fit would otherwise print test-plate numbers).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from config_utils import DEFAULT_CONFIG, load_config, paths_from_config  # noqa: E402
from n5k_data import N5K_FOV_DEG, class_grams, ingredient_map_for, load_depth_cm, parse_dish_line  # noqa: E402
from nutrition import NutritionTable  # noqa: E402
from volume_estimator import focal_px, plate_level, volume_cm3  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "nutrition5k"
OUT_CSV = REPO / "reports" / "step5_n5k_dishes.csv"
OUT_MD = REPO / "reports" / "step5_n5k_summary.md"
ANCHORS = list(range(15, 46))
CONFIG: Path = DEFAULT_CONFIG  # set from --config in __main__


def grams_by_class(depth_cm, boxes, classes, masks, f_px, cfg, table) -> dict[str, float]:
    """Raw depth-based grams per class name (no plausibility fallback)."""
    out: dict[str, float] = {}
    ring = int(cfg["ring_px"])
    for i in range(len(boxes)):
        name = table.by_id[int(classes[i])]
        z = plate_level(depth_cm, boxes[i], masks, ring)
        vol, _ = volume_cm3(depth_cm, masks[i], z, f_px, float(cfg["h_min_cm"]), float(cfg["h_max_cm"]))
        out[name] = out.get(name, 0.0) + vol * float(table.rows[name]["density_g_per_cm3"])
    return out


def calibrate(grams: dict[str, float], table) -> dict[str, float]:
    """Apply the table's per-food density factors (raw grams use the plain table density)."""
    factors = getattr(table, "factors", {})
    return {k: v * factors.get(k, 1.0) for k, v in grams.items()}


def anchor_scale(depth_cm, boxes, masks, ring_px: int, plate_cm: float) -> float:
    ref = float(np.median([plate_level(depth_cm, b, masks, ring_px) for b in boxes]))
    return plate_cm / ref if ref > 0 else 1.0


def dish_errors(true: dict[str, float], est: dict[str, float]) -> dict[str, float]:
    t = float(sum(true.values()))
    e = float(sum(est.get(c, 0.0) for c in true))  # only classes really on the plate
    found = sum(1 for c in true if est.get(c, 0.0) > 0)
    return {
        "true_g": t,
        "est_g": e,
        "abs_err_g": abs(e - t),
        "pct_err": (e - t) / t * 100 if t > 0 else float("nan"),
        "recall": found / len(true) if true else float("nan"),
    }


def pack(d: dict[str, float]) -> str:
    """{'pizza': 12.5, 'carrot': 3} -> 'carrot:3|pizza:12.5' (one CSV cell)."""
    return "|".join(f"{k}:{round(float(v), 3)}" for k, v in sorted(d.items()))


def unpack(s: str) -> dict[str, float]:
    return {k: float(v) for k, v in (x.split(":") for x in (s or "").split("|") if x)}


def area_grams(area_px: dict[str, float], cm_px: float, model) -> dict[str, float]:
    """Grams per class from mask pixels, one cm-per-pixel for the photo, and the fitted AreaModel."""
    return {k: model.grams(k, px * cm_px**2) for k, px in area_px.items()}


def det_recall(true_classes: str, det_classes: str) -> float:
    """Share of the plate's true foods that YOLO put at least one box on ('a|b' strings)."""
    t = [c for c in true_classes.split("|") if c]
    d = set(c for c in det_classes.split("|") if c)
    return sum(c in d for c in t) / len(t) if t else float("nan")


def tune_anchor(true_g: list[float], est_by_anchor: dict[int, list[float]]) -> tuple[int, bool]:
    """Anchor with the lowest median |% error|; flat=True when every anchor scores the same."""
    t = np.asarray(true_g, float)
    score = {a: float(np.median(np.abs((np.asarray(e, float) - t) / t))) for a, e in est_by_anchor.items()}
    best = min(score, key=score.get)
    return best, len(set(round(v, 6) for v in score.values())) == 1


def run(yolo: str | None = None) -> None:
    import cv2

    from predict import MealPredictor, _deduplicate, yolo_kwargs
    from segmenter import box_masks, expand_boxes

    dishes = {}
    for cafe in ("cafe1", "cafe2"):
        for line in (DATA / "metadata" / f"dish_metadata_{cafe}.csv").read_text(encoding="utf-8").splitlines():
            d = parse_dish_line(line)
            if d:
                dishes[d.dish_id] = d
    sel = list(csv.DictReader((DATA / "selected.csv").open()))

    mp = MealPredictor(CONFIG)
    ingr_map = ingredient_map_for(mp.table.rows)
    if yolo:  # score another detector with the same pipeline
        from ultralytics import YOLO

        mp.yolo = YOLO(yolo)
    mp.cfg["camera"]["scale_anchor"] = "plate"
    mp.cfg["camera"]["fov_deg"] = N5K_FOV_DEG  # this camera's lens is known
    vcfg, dcfg, ring = mp.cfg["volume"], mp.cfg["detection"], int(mp.cfg["volume"]["ring_px"])
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for n, s in enumerate(sel, 1):
        d = dishes[s["dish_id"]]
        folder = DATA / "dishes" / d.dish_id
        img = cv2.imread(str(folder / "rgb.png"))
        h, w = img.shape[:2]
        true_depth = load_depth_cm(folder / "depth_raw.png")
        if true_depth.shape != (h, w):
            true_depth = cv2.resize(true_depth, (w, h), interpolation=cv2.INTER_NEAREST)
        f = focal_px(w, N5K_FOV_DEG)
        truth = class_grams(d, ingr_map)

        det = mp.yolo.predict(img, **yolo_kwargs(dcfg, mp.default_conf))[0]
        boxes = det.boxes.xyxy.cpu().numpy()
        classes = det.boxes.cls.cpu().numpy().astype(int)
        scores = det.boxes.conf.cpu().numpy()
        row: dict[str, Any] = {"dish_id": d.dish_id, "split": s["split"], "true_kcal": d.total_kcal,
                               "true_classes": "|".join(sorted(truth)), "true_g_by_class": pack(truth),
                               "n_boxes": len(boxes), "img_w": w,
                               "max_box_frac": round(float(max(((b[2] - b[0]) * (b[3] - b[1]) for b in boxes), default=0.0)) / (w * h), 3)}
        if len(boxes):
            masks = None
            if mp.segmenter is not None:
                try:
                    masks = mp.segmenter(img, expand_boxes(boxes, float(vcfg["box_expand"]), w, h))
                except Exception as exc:  # same behaviour as predict(): fall back to boxes
                    print(f"[eval] MobileSAM failed on {d.dish_id}: {exc}")
            if masks is None or len(masks) != len(boxes):
                masks = box_masks(boxes, w, h)
            masks = _deduplicate(masks, scores)
            da = mp.depth(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            true_plate = float(np.median([plate_level(true_depth, b, masks, ring) for b in boxes]))
            da_plate = float(np.median([plate_level(da, b, masks, ring) for b in boxes]))
            row.update(true_plate_cm=round(true_plate, 2), da_plate_cm=round(da_plate, 2),
                       da_ratio=round(da_plate / true_plate, 3) if true_plate > 0 else float("nan"))
            gt = grams_by_class(true_depth, boxes, classes, masks, f, vcfg, mp.table)
            row["det_classes"] = "|".join(sorted(gt))
            apx: dict[str, float] = {}
            for i in range(len(boxes)):
                k = mp.table.by_id[int(classes[i])]
                apx[k] = apx.get(k, 0.0) + float(masks[i].sum())
            row["area_px"] = pack(apx)
            row.update({f"truedepth_{k}": v for k, v in dish_errors(truth, gt).items()})
            row["truedepth_cal_est_g"] = dish_errors(truth, calibrate(gt, mp.table))["est_g"]
            for a in ANCHORS:
                sc = anchor_scale(da, boxes, masks, ring, float(a))
                ga = grams_by_class(da * sc, boxes, classes, masks, f, vcfg, mp.table)
                row[f"da{a}_est_g"] = dish_errors(truth, ga)["est_g"]
                row[f"da{a}_cal_est_g"] = dish_errors(truth, calibrate(ga, mp.table))["est_g"]
        else:
            row.update(true_plate_cm=float("nan"), da_plate_cm=float("nan"), da_ratio=float("nan"), det_classes="", area_px="")
            row.update({f"truedepth_{k}": v for k, v in dish_errors(truth, {}).items()})
            row["truedepth_cal_est_g"] = 0.0
            for a in ANCHORS:
                row[f"da{a}_est_g"] = row[f"da{a}_cal_est_g"] = 0.0

        for tag, method in (("pipeline", "area"), ("pipeline_vol", "volume")):
            if method == "area" and mp.area_model is None:
                continue  # first run: no grams-per-cm2 fitted yet
            p = mp.predict(folder / "rgb.png", method=method)
            pg: dict[str, float] = {}
            for it in p["items"]:
                pg[it["food_name"]] = pg.get(it["food_name"], 0.0) + it["estimated_mass_g"]
            row.update({f"{tag}_est_g": dish_errors(truth, pg)["est_g"], f"{tag}_kcal": p["total_calories"],
                        f"{tag}_n_items": len(p["items"]),
                        f"{tag}_n_fallback": sum(it["volume_source"] == "fallback" for it in p["items"]),
                        f"{tag}_needs_review": int(bool(p.get("needs_review")))})
        rows.append(row)
        if n % 25 == 0:
            print(f"{n}/{len(sel)}  {time.time() - t0:.0f}s", flush=True)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with OUT_CSV.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"saved {OUT_CSV}")


def _pct(est, true):
    est, true = np.asarray(est, float), np.asarray(true, float)
    return (est - true) / true * 100


def _stats(est, true) -> str:
    p = _pct(est, true)
    a = np.abs(p)
    return (f"median abs {np.median(a):.0f}% · mean abs {np.mean(a):.0f}% · median signed {np.median(p):+.0f}% · "
            f"MAE {np.mean(np.abs(np.asarray(est) - np.asarray(true))):.0f} g · within ±25%: {np.mean(a <= 25) * 100:.0f}%")


def summarise() -> None:
    rows = list(csv.DictReader(OUT_CSV.open()))
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")  # noqa: E731
    for r in rows:
        r["det_recall"] = det_recall(r["true_classes"], r.get("det_classes") or "")
    paths = paths_from_config(load_config(CONFIG))
    cal_path = paths["area_calibration"]
    n_classes = len(NutritionTable(paths["nutrition_table"]).rows)
    am = None
    if cal_path.exists():
        from area_mass import AreaModel

        am = AreaModel(cal_path, NutritionTable(paths["nutrition_table"]).rows)
    for r in rows:  # area x grams-per-cm2 with the TRUE camera distance: the best the area method can do
        ok = am is not None and r.get("area_px") and math.isfinite(f(r, "true_plate_cm"))
        ga = area_grams(unpack(r["area_px"]), f(r, "true_plate_cm") / focal_px(int(f(r, "img_w")), N5K_FOV_DEG), am) if ok else {}
        r["area_true_est_g"] = dish_errors(unpack(r["true_g_by_class"]), ga)["est_g"] if am is not None else ""
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    full = lambda rs: [r for r in rs if r["det_recall"] == 1]  # noqa: E731
    tg = lambda rs: [f(r, "truedepth_true_g") for r in rs]  # noqa: E731
    col = lambda rs, k: [f(r, k) for r in rs]  # noqa: E731

    # Tune on train plates where YOLO boxed every true food (misses would make every anchor score -100%).
    ftr = full(tr)
    best, flat = tune_anchor(tg(ftr), {a: col(ftr, f"da{a}_est_g") for a in ANCHORS})
    best_c, _ = tune_anchor(tg(ftr), {a: col(ftr, f"da{a}_cal_est_g") for a in ANCHORS})
    edge = best in (ANCHORS[0], ANCHORS[-1])
    ratio = float(np.median(np.asarray(col(ftr, "truedepth_est_g")) / np.asarray(tg(ftr))))
    w = int(f(ftr[0], "img_w")) if ftr and "img_w" in ftr[0] else 640
    fov_fit = math.degrees(2 * math.atan((w / 2) / (focal_px(w, N5K_FOV_DEG) * math.sqrt(ratio))))

    def stats_rows(rs, label_prefix=""):
        t = tg(rs)
        out = [f"| {label_prefix}Volume: true depth (sensor) | {_stats(col(rs, 'truedepth_est_g'), t)} |",
               f"| {label_prefix}Volume: true depth + density calibration | {_stats(col(rs, 'truedepth_cal_est_g'), t)} |",
               f"| {label_prefix}Volume: Depth Anything + {best_c} cm + calibration (tuned) | {_stats(col(rs, f'da{best_c}_cal_est_g'), t)} |"]
        if "pipeline_vol_est_g" in rs[0]:
            out.append(f"| {label_prefix}**Old app: volume method** (40 cm, calibration, fallback) | {_stats(col(rs, 'pipeline_vol_est_g'), t)} |")
        if am is not None:
            out.append(f"| {label_prefix}Area: true camera distance (best case for area) | {_stats(col(rs, 'area_true_est_g'), t)} |")
        if "pipeline_est_g" in rs[0]:
            out.append(f"| {label_prefix}**New app: area method** (Depth Anything distance ÷ {am.da_distance_ratio if am else '?'}, fallback) | {_stats(col(rs, 'pipeline_est_g'), t)} |")
        return out

    L = ["# Step 5 on Nutrition5k — results", "",
         f"Dishes: {len(rows)} (train {len(tr)}, test {len(te)}). Config: {Path(CONFIG).name}. Truth = weighed grams of the plate's foods that map to our {n_classes} classes.",
         "Foods YOLO missed count as 0 g. Test numbers are scored once, after tuning on train.", "",
         "## Tuned on train (plates where YOLO boxed every true food)",
         f"- Train plates used: {len(ftr)}. Best plate distance for Depth Anything: **{best} cm** (shipped 40 cm)"
         + (" — objective was flat, value is not meaningful" if flat else "")
         + (" — at the edge of the 15–45 cm grid" if edge else "") + ".",
         f"- True-depth grams ÷ weighed grams (median): {ratio:.2f}. If all of that were focal length, FoV would be {fov_fit:.1f}° "
         f"(spec {N5K_FOV_DEG}°); it also contains plate-level and density error, so treat it as an upper bound, not a measured FoV.", ""]

    for name, rs in (("TEST", te), ("TRAIN (reference)", tr)):
        withbox = [r for r in rs if f(r, "n_boxes") > 0]
        dr = np.array(col(withbox, "da_ratio"))
        dr = dr[np.isfinite(dr)]
        tk = np.array(col(rs, "true_kcal"))
        fr = full(rs)
        app_lines = []
        for tag, label in (("pipeline_vol", "Old app (volume)"), ("pipeline", "New app (area)")):
            if f"{tag}_kcal" not in rs[0]:
                continue
            items = sum(col(rs, f"{tag}_n_items"))
            pk = np.array(col(rs, f"{tag}_kcal"))
            app_lines.append(f"- {label}: kcal MAE {np.mean(np.abs(pk - tk)):.0f} kcal (true mean {tk.mean():.0f}); "
                             f"fallback {sum(col(rs, f'{tag}_n_fallback')) / max(items, 1) * 100:.0f}% of {items:.0f} items.")
        L += [f"## {name}: {len(rs)} dishes", "",
              f"- YOLO put ≥1 box on {len(withbox)}/{len(rs)} photos; share of true foods boxed: {np.mean([r['det_recall'] for r in rs]) * 100:.0f}%; every food boxed on {len(fr)} plates.",
              f"- Depth Anything plate distance ÷ true distance: median {np.median(dr):.2f} (IQR {np.percentile(dr, 25):.2f}–{np.percentile(dr, 75):.2f}); true plate distance median {np.nanmedian(col(withbox, 'true_plate_cm')):.1f} cm.",
              "", "| All plates | Error vs weighed |", "|---|---|", *stats_rows(rs), "",
              f"| Only plates with every food boxed ({len(fr)}) | Error vs weighed |", "|---|---|", *stats_rows(fr), "",
              *app_lines,
              "- kcal is rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.", ""]

    # Plate-ring check: when a box covers the whole plate the ring lands on the table, so the plate reads as food.
    big = [r for r in full(rows) if f(r, "max_box_frac") >= 0.3]
    small = [r for r in full(rows) if f(r, "max_box_frac") < 0.3]
    L += ["## Check: does the plate ring explain the true-depth over-estimate?", "",
          "Hypothesis (from code review): when a box covers the whole plate, the ring used for the plate level lands on the table, "
          "so the plate is counted as food. If true, big boxes should over-estimate more. Compare:", "",
          "| Plates with every food boxed | Plates | True-depth error |", "|---|---|---|"]
    for label, rs in (("largest box < 30% of photo", small), ("largest box ≥ 30% of photo", big)):
        if rs:
            L.append(f"| {label} | {len(rs)} | {_stats(col(rs, 'truedepth_est_g'), tg(rs))} |")

    hit: dict[str, list[int]] = {}
    for r in rows:
        det = set((r.get("det_classes") or "").split("|"))
        for c in r["true_classes"].split("|"):
            hit.setdefault(c, []).append(int(c in det))
    L += ["", f"## Detection rate per food (all {len(rows)} plates)", "",
          ", ".join(f"{c} {np.mean(v) * 100:.0f}% (n={len(v)})" for c, v in sorted(hit.items(), key=lambda kv: -len(kv[1]))), ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--yolo", default=None, help="YOLO weights to use instead of models/best.pt")
    ap.add_argument("--config", default=None, help="pipeline config (default: 25 classes)")
    ap.add_argument("--no-summary", action="store_true", help="run only, don't print/write the report")
    ap.add_argument("--tag", default="", help="suffix for the report files, e.g. _n5k")
    a = ap.parse_args()
    CONFIG = Path(a.config) if a.config else DEFAULT_CONFIG
    OUT_CSV = OUT_CSV.with_name(f"step5_n5k_dishes{a.tag}.csv")
    OUT_MD = OUT_MD.with_name(f"step5_n5k_summary{a.tag}.md")
    if not a.summary:
        run(a.yolo)
    if not a.no_summary:
        summarise()
