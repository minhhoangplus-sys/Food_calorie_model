"""Step 5 inference: predict_meal(image_path) -> JSON-ready dict.

Pipeline per photo:
    YOLO11n boxes + labels -> MobileSAM masks (boxes +5%)
    -> grams per food, one of two ways (mass.method in pipeline_config.yaml):
         area   (default): camera distance (camera.distance_source): "fixed" = camera_distance_cm (app default
                           30 cm, user told to hold the phone ~30 cm above the plate) or "depth_anything" =
                           Depth Anything plate distance / its known error ratio (Depth Anything is only loaded then)
                           -> cm per pixel (with the lens from the photo's EXIF) -> mask area in cm2 x grams-per-cm2
         volume (old)    : plate level, heights, volume (only mask pixels) x density
    -> size check -> kcal, portion from the nutrition table -> fallback to the standard serving if implausible.

CLI:
    python pipeline/predict.py --image path/to/photo.jpg [--conf 0.25] [--no-sam] [--config pipeline/configs/pipeline_config_28.yaml]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

try:  # works both as `python pipeline/predict.py` and as `from pipeline.predict import ...`
    from area_mass import AreaModel, cm_per_px
    from camera_lens import lens_for_image
    from nutrition import NutritionTable
    from segmenter import box_masks, expand_boxes
    from volume_estimator import estimate_item, plate_level
except ImportError:  # pragma: no cover
    from .area_mass import AreaModel, cm_per_px
    from .camera_lens import lens_for_image
    from .nutrition import NutritionTable
    from .segmenter import box_masks, expand_boxes
    from .volume_estimator import estimate_item, plate_level

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
DEFAULT_CONFIG = PIPELINE_DIR / "pipeline_config.yaml"


def yolo_kwargs(det_cfg: dict[str, Any], conf: float) -> dict[str, Any]:
    """Arguments for YOLO.predict from the `detection` config. agnostic_nms (default off) keeps only the
    most confident box when boxes of DIFFERENT classes overlap more than nms_iou (one food, two names)."""
    return {"conf": float(conf), "iou": float(det_cfg["nms_iou"]), "imgsz": int(det_cfg["imgsz"]),
            "agnostic_nms": bool(det_cfg.get("agnostic_nms") or False), "verbose": False}


LARGE_RATIO = 1.5  # Large portion = 1.5x the standard serving (nutrition table S/M/L rule)


def decide_masses(names: list[str], px: list[int], grams: list[float], serving: dict[str, float], min_px: int,
                  ratio_ok: tuple[float, float], distance_ok: bool, gentle: bool) -> list[dict[str, Any]]:
    """Choose each item's grams: measured (area), standard serving (fallback) or 0 g (duplicate).

    Old rule (gentle=False): too few pixels, or grams outside ratio_ok x serving -> full standard serving.
    Gentle rule: a box with too few pixels is a duplicate (0 g) when the same food is measured in another box,
    and only one such box per unmeasured food gets a serving; a small but measured piece keeps its grams;
    grams above ratio_ok are clamped to a Large portion (1.5x serving); with no camera distance, one serving per food.
    Items are expected in YOLO order (most confident first)."""
    lo, hi = ratio_ok
    measured = {n for n, p in zip(names, px) if p >= min_px} if distance_ok else set()
    served: set[str] = set()
    out = []
    for n, p, g in zip(names, px, grams):
        s = serving[n]
        if not distance_ok:
            if gentle and n in served:
                d = {"source": "duplicate", "mass_g": 0.0, "reason": "no camera distance, food already counted"}
            else:
                d = {"source": "fallback", "mass_g": s, "reason": "no camera distance"}
                served.add(n)
        elif p < min_px:
            if gentle and (n in measured or n in served):
                d = {"source": "duplicate", "mass_g": 0.0, "reason": f"mask too small ({p} px), food already counted"}
            else:
                d = {"source": "fallback", "mass_g": s, "reason": f"mask too small ({p} px)"}
                served.add(n)
        elif g > hi * s:
            if gentle:
                d = {"source": "fallback", "mass_g": LARGE_RATIO * s,
                     "reason": f"mass {round(g, 1)} g above {hi}x serving, set to Large ({LARGE_RATIO}x serving)"}
            else:
                d = {"source": "fallback", "mass_g": s, "reason": f"mass {round(g, 1)} g above {hi}x serving"}
        elif g < lo * s:
            if gentle:
                d = {"source": "area", "mass_g": g, "reason": f"small portion kept ({round(g, 1)} g < {lo}x serving)"}
            else:
                d = {"source": "fallback", "mass_g": s, "reason": f"mass {round(g, 1)} g below {lo}x serving"}
        else:
            d = {"source": "area", "mass_g": g, "reason": None}
        out.append(d)
    return out


def review_flags(items: list[dict[str, Any]], distance_cm: float, distance_ok: tuple[float, float],
                 review_conf: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Add needs_review to each item and to the meal, so the app can ask the user to check.

    An item is flagged when its grams are a standard serving (fallback) or a small portion kept as measured;
    a measured item whose grams-per-cm2 is a guess (g_per_cm2_source "thickness": no weighed plates for that food)
    is flagged too; every item is flagged when the camera distance is outside distance_ok (cm).
    With review_conf set, an item whose YOLO confidence is below it is flagged so the user confirms the food
    name (0.6 in the app: on VFN val it catches 58% of wrong-food boxes and flags 14% of right ones).
    Duplicate boxes (0 g) are never flagged."""
    lo, hi = distance_ok
    odd_distance = not (lo <= distance_cm <= hi)
    reasons: list[str] = []
    if odd_distance:
        reasons.append(f"camera distance {round(distance_cm, 1)} cm outside {lo}-{hi} cm")
    for it in items:
        if it["volume_source"] == "duplicate":
            it["needs_review"] = False
            continue
        flag = odd_distance
        if it["volume_source"] == "fallback":
            flag = True
            reasons.append(f"{it.get('food_name', 'food')}: standard serving used ({it.get('fallback_reason')})")
        elif it["volume_source"] == "area" and (it.get("fallback_reason") or "").startswith("small portion"):
            flag = True
            reasons.append(f"{it.get('food_name', 'food')}: {it['fallback_reason']}")
        elif it["volume_source"] == "area" and it.get("g_per_cm2_source") == "thickness":
            flag = True
            reasons.append(f"{it.get('food_name', 'food')}: grams per cm2 is a guess (no weighed plates for this food)")
        conf = it.get("confidence")
        if review_conf is not None and conf is not None and conf < review_conf:
            flag = True
            reasons.append(f"{it.get('food_name', 'food')}: low confidence {conf:.2f} (< {review_conf}), please confirm the food")
        it["needs_review"] = flag
    return items, {"needs_review": bool(odd_distance or any(i["needs_review"] for i in items)), "review_reasons": reasons}


def _variant_fields(table: NutritionTable, name: str, mass_g: float) -> dict[str, Any]:
    """{'variants': [...]} for merged groups (chicken, red_meat) so the UI can offer the exact cut; {} otherwise."""
    v = table.variant_kcals(name, mass_g)
    return {"variants": v} if v else {}


def needs_depth(method: str, distance_source: str | None, camera_distance_cm: float | None = None) -> bool:
    """Depth Anything is only needed for the volume method or for area + depth_anything distance
    (not when the caller gives the camera distance)."""
    if method == "volume":
        return True
    return camera_distance_cm is None and (distance_source or "depth_anything") == "depth_anything"


def camera_distance(cam: dict[str, Any], override_cm: float | None, depth_anything_cm) -> float:
    """Camera-to-plate distance (cm) for the area method: the caller's value if given, else the config's
    fixed camera_distance_cm, else depth_anything_cm() (a function, so Depth Anything only runs when needed)."""
    if override_cm is not None:
        if not override_cm > 0:
            raise ValueError(f"camera_distance_cm must be > 0, got {override_cm}")
        return float(override_cm)
    if cam.get("distance_source", "depth_anything") == "fixed":
        return float(cam["camera_distance_cm"])
    return float(depth_anything_cm())


def _sibling(name: str):
    """Import another pipeline module, both when run as a script and as the package `pipeline`."""
    import importlib

    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name or not __package__:
            raise
        return importlib.import_module(f".{name}", __package__)


def _repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


class MealPredictor:
    """Loads the three models once; call predict(image_path) as often as you like."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, use_sam: bool | None = None):
        with Path(config_path).open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        m = self.cfg["models"]
        self.use_sam = m["use_sam"] if use_sam is None else use_sam

        from ultralytics import YOLO

        self.yolo = YOLO(str(_repo_path(m["yolo_weights"])))
        self._depth = None  # Depth Anything: loaded on first use only (not needed with a fixed distance)
        self.segmenter = None
        if self.use_sam:
            self.segmenter = _sibling("segmenter").Segmenter(str(_repo_path(m["sam_weights"])))
        cal = self.cfg["data"].get("density_calibration")
        self.table = NutritionTable(
            _repo_path(self.cfg["data"]["nutrition_table"]), _repo_path(cal) if cal else None
        )

        mass = self.cfg.get("mass", {"method": "volume"})
        self.method = mass["method"]
        self.area_model = None
        if mass.get("area_calibration") and _repo_path(mass["area_calibration"]).exists():
            self.area_model = AreaModel(_repo_path(mass["area_calibration"]), self.table.rows)

        conf = self.cfg["detection"]["conf_threshold"]
        if conf is None:
            meta = json.loads(_repo_path(m["model_meta"]).read_text(encoding="utf-8"))
            conf = meta["recommended_conf_threshold"]
        self.default_conf = float(conf)

    @property
    def depth(self):
        """Depth Anything V2 Metric, loaded the first time it is needed."""
        if self._depth is None:
            self._depth = _sibling("depth_estimator").DepthEstimator(self.cfg["models"]["depth_model"])
        return self._depth

    def predict(
        self, image_path: str | Path, conf_threshold: float | None = None, method: str | None = None,
        lens_mm_35: float | None = None, camera_distance_cm: float | None = None,
    ) -> dict[str, Any]:
        """lens_mm_35: the phone's 35 mm-equivalent lens, if the caller knows it (else read from the photo file).
        camera_distance_cm: camera-to-plate distance, if the caller knows it (else from the config: fixed 30 cm)."""
        import cv2

        t0 = time.perf_counter()
        image_bgr = cv2.imread(str(image_path))  # applies the EXIF rotation tag, like Ultralytics does
        if image_bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        h, w = image_bgr.shape[:2]
        conf = self.default_conf if conf_threshold is None else float(conf_threshold)
        method = method or self.method
        if method == "area" and self.area_model is None:
            raise FileNotFoundError("mass.method is 'area' but mass.area_calibration is missing; run pipeline/eval/fit_area.py")
        det_cfg, vol_cfg = self.cfg["detection"], self.cfg["volume"]
        timings: dict[str, float] = {}

        # 1. What and where: YOLO
        t = time.perf_counter()
        det = self.yolo.predict(image_bgr, **yolo_kwargs(det_cfg, conf))[0]
        boxes = det.boxes.xyxy.cpu().numpy() if det.boxes is not None else np.zeros((0, 4))
        classes = det.boxes.cls.cpu().numpy().astype(int) if det.boxes is not None else np.zeros(0, int)
        scores = det.boxes.conf.cpu().numpy() if det.boxes is not None else np.zeros(0)
        timings["yolo_ms"] = (time.perf_counter() - t) * 1000

        if len(boxes) == 0:
            timings["total_ms"] = (time.perf_counter() - t0) * 1000
            return {"items": [], "total_calories": 0.0, "needs_review": True, "review_reasons": ["no food found"],
                    "image_size": [w, h], "timings_ms": _round(timings)}

        # 2. Exact outlines: MobileSAM on boxes enlarged by 5%
        t = time.perf_counter()
        masks = None
        if self.segmenter is not None:
            try:
                masks = self.segmenter(image_bgr, expand_boxes(boxes, float(vol_cfg["box_expand"]), w, h))
            except Exception as exc:  # keep the pipeline alive; fall back to boxes
                print(f"[predict] MobileSAM failed, using boxes: {exc}")
        if masks is None or len(masks) != len(boxes):
            masks = box_masks(boxes, w, h)
        masks = _deduplicate(masks, scores)
        timings["sam_ms"] = (time.perf_counter() - t) * 1000

        # 3. How far away is every pixel: metric depth on the full photo (skipped with a fixed camera distance)
        cam = self.cfg["camera"]
        depth_cm = None
        if needs_depth(method, cam.get("distance_source"), camera_distance_cm):
            t = time.perf_counter()
            depth_cm = self.depth(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            timings["depth_ms"] = (time.perf_counter() - t) * 1000

        # 4. Grams -> kcal for each food
        t = time.perf_counter()
        lens = lens_for_image(image_path, w, h, float(cam["fov_deg"]), bool(cam.get("use_exif_lens", True)), lens_mm_35)
        f_px = lens["focal_px"]
        lens_out = {"focal_source": lens["focal_source"], "lens_mm_35": lens["lens_mm_35"]}
        if method == "area":
            out = self._area_items(boxes, classes, scores, masks, depth_cm, f_px, w, h, timings, t, t0,
                                   camera_distance_cm)
            out.update(lens_out)
            return out
        depth_scale = 1.0
        if cam.get("scale_anchor", "none") == "plate":
            # One scale for the whole photo: median plate level of all foods -> assumed_plate_cm.
            ring = int(vol_cfg["ring_px"])
            ref = float(np.median([plate_level(depth_cm, boxes[i], masks, ring) for i in range(len(boxes))]))
            if ref > 0:
                depth_scale = float(cam["assumed_plate_cm"]) / ref
                depth_cm = depth_cm * depth_scale
        ratio_ok = tuple(vol_cfg["mass_ok_ratio"])
        items = []
        for i in range(len(boxes)):
            name = self.table.by_id[int(classes[i])]
            geo = estimate_item(depth_cm, masks[i], boxes[i], masks, f_px, vol_cfg)
            if geo["volume_source"] == "depth":
                food = self.table.from_volume(name, geo["volume_cm3"])
                if not self.table.mass_is_plausible(name, food["estimated_mass_g"], ratio_ok):
                    geo["volume_source"] = "fallback"
                    geo["fallback_reason"] = (
                        f"mass {food['estimated_mass_g']} g outside {ratio_ok[0]}-{ratio_ok[1]}x serving"
                    )
            if geo["volume_source"] == "fallback":
                food = self.table.standard_serving(name)
            items.append(
                {
                    "class_id": int(classes[i]),
                    "food_name": name,
                    "bbox": [round(float(v), 1) for v in boxes[i]],
                    "confidence": round(float(scores[i]), 3),
                    "volume_cm3": geo["volume_cm3"],
                    **food,
                    "volume_source": geo["volume_source"],
                    "fallback_reason": geo["fallback_reason"],
                    "mask_area_px": geo["mask_area_px"],
                    "real_width_cm": geo["real_width_cm"],
                    "plate_cm": geo["plate_cm"],
                    **_variant_fields(self.table, name, food["estimated_mass_g"]),
                }
            )
        timings["volume_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        return {
            "items": items,
            "total_calories": round(sum(it["kcal"] for it in items), 1),
            "image_size": [w, h],
            "focal_px": round(f_px, 1),
            **lens_out,
            "depth_scale": round(depth_scale, 3),
            "mass_method": "volume",
            "timings_ms": _round(timings),
        }

    def _area_items(self, boxes, classes, scores, masks, depth_cm, f_px, w, h, timings, t, t0,
                    distance_override: float | None = None) -> dict[str, Any]:
        """grams = mask area (cm2) x grams-per-cm2; cm per pixel from the corrected camera distance."""
        cam, vol_cfg, am = self.cfg["camera"], self.cfg["volume"], self.area_model
        assert am is not None
        ring = int(vol_cfg["ring_px"])
        distance = camera_distance(cam, distance_override, lambda: am.true_distance_cm(
            float(np.median([plate_level(depth_cm, boxes[i], masks, ring) for i in range(len(boxes))]))))
        cmpx = cm_per_px(distance, f_px)
        ratio_ok = tuple(vol_cfg["mass_ok_ratio"])
        names = [self.table.by_id[int(c)] for c in classes]
        pxs = [int(m.sum()) for m in masks]
        areas = [p * cmpx**2 for p in pxs]
        decisions = decide_masses(
            names, pxs, [am.grams(n, a) for n, a in zip(names, areas)],
            {n: float(self.table.rows[n]["standard_serving_g"]) for n in set(names)},
            int(vol_cfg["min_kept_px"]), ratio_ok, distance > 0,
            bool(self.cfg.get("mass", {}).get("gentle_fallback") or False),
        )
        items = []
        for i, dec in enumerate(decisions):
            name, px, area = names[i], pxs[i], areas[i]
            source, reason = dec["source"], dec["reason"]
            food = self.table.from_mass(name, dec["mass_g"])
            items.append(
                {
                    "class_id": int(classes[i]),
                    "food_name": name,
                    "bbox": [round(float(v), 1) for v in boxes[i]],
                    "confidence": round(float(scores[i]), 3),
                    "area_cm2": round(area, 1),
                    "g_per_cm2": round(am.g_per_cm2(name), 3),
                    "g_per_cm2_source": am.source(name),
                    **food,
                    "volume_source": source,
                    "fallback_reason": reason,
                    "mask_area_px": px,
                    **_variant_fields(self.table, name, food["estimated_mass_g"]),
                }
            )
        rc = self.cfg["detection"].get("review_conf")
        items, review = review_flags(items, distance, tuple(cam.get("review_distance_cm", [18.0, 75.0])),
                                     None if rc is None else float(rc))
        timings["volume_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return {
            "items": items,
            "total_calories": round(sum(it["kcal"] for it in items), 1),
            **review,
            "image_size": [w, h],
            "focal_px": round(f_px, 1),
            "camera_distance_cm": round(distance, 1),
            "cm_per_px": round(cmpx, 4),
            "mass_method": "area",
            "timings_ms": _round(timings),
        }


def _deduplicate(masks: list[np.ndarray], scores: np.ndarray) -> list[np.ndarray]:
    """Give each pixel to at most one food (the more confident one), so overlaps aren't counted twice."""
    claimed = np.zeros_like(masks[0], dtype=bool)
    out: list[np.ndarray | None] = [None] * len(masks)
    for i in np.argsort(-scores):
        own = masks[i] & ~claimed
        claimed |= own
        out[i] = own
    return out  # type: ignore[return-value]


def _round(d: dict[str, float]) -> dict[str, float]:
    return {k: round(v, 1) for k, v in d.items()}


_PREDICTOR: MealPredictor | None = None


def predict_meal(
    image_path: str | Path, conf_threshold: float | None = None, lens_mm_35: float | None = None,
    camera_distance_cm: float | None = None,
) -> dict[str, Any]:
    """The handover function for ICT: loads models on first call (a few seconds), then reuses them.

    lens_mm_35: pass the phone's 35 mm-equivalent lens if you know it (e.g. from your own camera
    screen). Otherwise it is read from the photo file, so pass the ORIGINAL file, not a re-saved copy.
    camera_distance_cm: pass it if your app knows how high the phone was; default = 30 cm (config).
    Not thread-safe: call it from one worker at a time.
    """
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = MealPredictor()
    return _PREDICTOR.predict(image_path, conf_threshold, lens_mm_35=lens_mm_35, camera_distance_cm=camera_distance_cm)


def main() -> None:
    ap = argparse.ArgumentParser(description="Estimate calories for every food in one photo.")
    ap.add_argument("--image", required=True)
    ap.add_argument("--config", default=None, help="pipeline config (default pipeline_config.yaml = 25 classes; pipeline_config_28.yaml = old)")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--no-sam", action="store_true", help="use whole boxes instead of MobileSAM masks")
    ap.add_argument("--anchor", choices=["plate", "none"], default=None, help="override camera.scale_anchor")
    ap.add_argument("--method", choices=["area", "volume"], default=None, help="override mass.method")
    ap.add_argument("--lens-mm", type=float, default=None, help="phone lens, 35 mm equivalent (default: read from the photo)")
    ap.add_argument("--distance-cm", type=float, default=None, help="camera-to-plate distance (default: from the config)")
    args = ap.parse_args()
    predictor = MealPredictor(args.config or DEFAULT_CONFIG, use_sam=False if args.no_sam else None)
    if args.anchor:
        predictor.cfg["camera"]["scale_anchor"] = args.anchor
    print(json.dumps(predictor.predict(args.image, args.conf, args.method, lens_mm_35=args.lens_mm,
                                                 camera_distance_cm=args.distance_cm), indent=2))


if __name__ == "__main__":
    main()
