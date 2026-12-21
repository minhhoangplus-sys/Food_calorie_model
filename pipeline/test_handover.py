"""Step 7 handover self-check for the ICT team: run ONE command, read PASS / FAIL.

    python pipeline/test_handover.py                      # sample photo, compared with the DS team's own result
    python pipeline/test_handover.py --image my_meal.jpg  # your own photo (prints the JSON, no comparison)

Checks, in order:
  1. every model / data file the app needs is in place,
  2. the models load and predict_meal() runs,
  3. the JSON has every field the backend relies on, with sane values,
  4. (sample photo only) the foods and kcal match what the DS team got (kcal within 5%),
and writes a debug picture with the boxes (default: handover_debug.jpg next to this folder).

Run it from the folder that holds pipeline/, models/ and data/. Exit code 0 = PASS, 1 = FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]  # the folder holding pipeline/, models/, data/

# Everything the app loads at run time (paths relative to ROOT). The build script ships exactly these + docs.
RUNTIME_FILES = [
    "pipeline/predict.py",
    "pipeline/segmenter.py",
    "pipeline/area_mass.py",
    "pipeline/camera_lens.py",
    "pipeline/nutrition.py",
    "pipeline/volume_estimator.py",
    "pipeline/depth_estimator.py",
    "pipeline/pipeline_config.yaml",
    "models/best_n5k_25_clean.pt",
    "models/mobile_sam.pt",
    "models/model_meta_25.json",
    "models/v1_25class/nutrition_density_table.json",
    "data/area_calibration_25_clean_lensfix.json",
    "data/density_calibration_25.json",
]
SAMPLE = "sample/sample_meal.png"
EXPECTED = "sample/expected_output.json"
SAMPLE_META_KEYS = ("sample_source", "sample_lens_mm_35", "sample_camera_distance_cm", "sample_truth")
KCAL_TOL = 0.05  # 5%: CPU and GPU give slightly different numbers

TOP_FIELDS = {"items": list, "total_calories": (int, float), "needs_review": bool, "review_reasons": list,
              "image_size": list, "timings_ms": dict}
TOP_FIELDS_WITH_FOOD = {"mass_method": str, "camera_distance_cm": (int, float)}
ITEM_FIELDS = {"class_id": int, "food_name": str, "bbox": list, "confidence": (int, float),
               "estimated_mass_g": (int, float), "portion_preset": str, "kcal": (int, float),
               "volume_source": str, "needs_review": bool}


def check_files(root: Path) -> list[str]:
    """Runtime files missing under root."""
    return [f for f in RUNTIME_FILES if not (Path(root) / f).is_file()]


def _type_problems(d: dict[str, Any], fields: dict[str, Any], where: str) -> list[str]:
    out = []
    for k, t in fields.items():
        if k not in d:
            out.append(f"{where}: missing field '{k}'")
        elif isinstance(d[k], bool) and t in ((int, float), int):
            out.append(f"{where}: '{k}' is a bool, expected a number")
        elif not isinstance(d[k], t):
            out.append(f"{where}: '{k}' has type {type(d[k]).__name__}")
    return out


def check_schema(result: dict[str, Any], food_names: set[str]) -> list[str]:
    """Problems with predict_meal()'s JSON; [] = fine."""
    problems = _type_problems(result, TOP_FIELDS, "meal")
    items = result.get("items") or []
    if items:
        problems += _type_problems(result, TOP_FIELDS_WITH_FOOD, "meal")
    for i, it in enumerate(items):
        where = f"item {i}"
        problems += _type_problems(it, ITEM_FIELDS, where)
        if it.get("food_name") not in food_names:
            problems.append(f"{where}: unknown food '{it.get('food_name')}'")
        c = it.get("confidence")
        if isinstance(c, (int, float)) and not 0 <= c <= 1:
            problems.append(f"{where}: confidence {c} not in 0-1")
        b = it.get("bbox")
        if isinstance(b, list) and (len(b) != 4 or not (b[0] <= b[2] and b[1] <= b[3])):
            problems.append(f"{where}: bbox {b} is not [xmin, ymin, xmax, ymax]")
        for k in ("estimated_mass_g", "kcal"):
            v = it.get(k)
            if isinstance(v, (int, float)) and v < 0:
                problems.append(f"{where}: {k} {v} < 0")
    if all("kcal" in it for it in items) and isinstance(result.get("total_calories"), (int, float)):
        s = sum(it["kcal"] for it in items)
        if abs(s - result["total_calories"]) > 0.5 + 0.001 * s:
            problems.append(f"meal: total_calories {result['total_calories']} != sum of items {round(s, 1)}")
    return problems


def compare_expected(result: dict[str, Any], expected: dict[str, Any], tol: float = KCAL_TOL) -> list[str]:
    """Same foods (with grams > 0) and total kcal within tol of the DS team's run; [] = match."""
    def foods(r):
        return sorted(it["food_name"] for it in r["items"] if it.get("estimated_mass_g", 0) > 0)

    problems = []
    if foods(result) != foods(expected):
        problems.append(f"foods {foods(result)} != expected {foods(expected)}")
    e, g = expected["total_calories"], result["total_calories"]
    if abs(g - e) > tol * max(e, 1.0):
        problems.append(f"total_calories {g} differs from expected {e} by more than {round(tol * 100)}%")
    return problems


def _label(img, text: str, x: int, y_bottom: int, scale: float, color) -> None:
    """Text on a dark strip so it stays readable on a white plate."""
    import cv2

    th = max(1, round(2 * scale))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    cv2.rectangle(img, (x, y_bottom - tht - base - 4), (x + tw + 6, y_bottom), (20, 20, 20), -1)
    cv2.putText(img, text, (x + 3, y_bottom - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_debug(image_path: Path, result: dict[str, Any], out_path: Path) -> None:
    """Boxes + 'food 123 g 45 kcal' labels; orange = needs_review."""
    import cv2

    img = cv2.imread(str(image_path))
    s = max(1.0, max(img.shape[:2]) / 800)
    for it in result["items"]:
        if it.get("volume_source") == "duplicate":
            continue
        x0, y0, x1, y1 = (int(v) for v in it["bbox"])
        color = (0, 140, 255) if it.get("needs_review") else (60, 180, 60)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, max(2, int(2 * s)))
        label = f"{it['food_name']} {it['estimated_mass_g']:.0f}g {it['kcal']:.0f}kcal"
        _label(img, label, x0, max(y0, int(20 * s)), 0.5 * s, color)
    _label(img, f"total {result['total_calories']:.0f} kcal", 0, int(30 * s), 0.8 * s, (255, 255, 255))
    cv2.imwrite(str(out_path), img)


def sample_root(root: Path) -> Path:
    """sample/ in the package; handover/sample/ in the DS repo."""
    return root if (root / SAMPLE).is_file() else root / "handover"


def _line(ok: bool, text: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {text}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that the food calorie module works on this machine.")
    ap.add_argument("--image", default=None, help=f"photo to test (default: {SAMPLE})")
    ap.add_argument("--out", default=str(ROOT / "handover_debug.jpg"), help="debug picture with boxes")
    ap.add_argument("--lens-mm", type=float, default=None, help="35 mm-equivalent lens (default: from the photo)")
    ap.add_argument("--distance-cm", type=float, default=None, help="camera-to-plate cm (default: config, 30)")
    ap.add_argument("--write-expected", action="store_true", help="(DS team) save this run as the sample's expected result")
    ap.add_argument("--quiet", action="store_true", help="don't print the full JSON")
    a = ap.parse_args(argv)

    print(f"Food calorie module self-check (folder: {ROOT})")
    failed = False

    missing = check_files(ROOT)
    _line(not missing, "all model / data files present" + (f" - missing: {missing}" if missing else ""))
    if missing:
        return 1

    sample = a.image is None
    sroot = sample_root(ROOT)
    image = sroot / SAMPLE if sample else Path(a.image)
    exp_path = sroot / EXPECTED
    lens, dist = a.lens_mm, a.distance_cm
    expected, meta = None, {}
    if sample and exp_path.is_file():
        meta = json.loads(exp_path.read_text(encoding="utf-8"))
        expected = None if a.write_expected else meta
        # The sample is a lab photo (no EXIF): use its known lens and camera height unless told otherwise.
        lens = meta.get("sample_lens_mm_35") if lens is None else lens
        dist = meta.get("sample_camera_distance_cm") if dist is None else dist
    if not image.is_file():
        _line(False, f"photo not found: {image}")
        return 1

    sys.path.insert(0, str(ROOT / "pipeline"))
    try:
        import predict  # noqa: WPS433

        t = time.perf_counter()
        result = predict.predict_meal(image, lens_mm_35=lens, camera_distance_cm=dist)
        first_s = time.perf_counter() - t
        t = time.perf_counter()
        predict.predict_meal(image, lens_mm_35=lens, camera_distance_cm=dist)
        second_s = time.perf_counter() - t
    except Exception as exc:  # report, don't crash
        _line(False, f"predict_meal() raised {type(exc).__name__}: {exc}")
        return 1
    _line(True, f"models loaded and predict_meal() ran (first call {first_s:.1f} s incl. loading, next call {second_s:.2f} s)")

    names = set(json.loads((ROOT / "models/model_meta_25.json").read_text(encoding="utf-8"))["names"])
    problems = check_schema(result, names)
    _line(not problems, "JSON has every field with sane values" + "".join(f"\n         - {p}" for p in problems))
    failed |= bool(problems)

    if expected is not None:
        diff = compare_expected(result, expected)
        _line(not diff, f"same result as the DS team (foods + kcal within {round(KCAL_TOL * 100)}%)"
              + "".join(f"\n         - {p}" for p in diff))
        failed |= bool(diff)

    try:
        draw_debug(image, result, Path(a.out))
        _line(True, f"debug picture written: {a.out}")
    except Exception as exc:
        _line(False, f"debug picture failed: {exc}")
        failed = True

    if a.write_expected and sample:
        keep = {k: meta[k] for k in SAMPLE_META_KEYS if k in meta}
        keep.update(sample_lens_mm_35=lens, sample_camera_distance_cm=dist)
        exp_path.write_text(json.dumps({**keep, **result}, indent=2) + "\n", encoding="utf-8")
        print(f"  wrote {exp_path}")

    if not a.quiet:
        print(json.dumps(result, indent=2))
    print("\nRESULT:", "FAIL" if failed else "PASS",
          f"- {len([i for i in result['items'] if i.get('estimated_mass_g', 0) > 0])} foods,"
          f" {result['total_calories']:.0f} kcal" + (", please check flagged" if result.get("needs_review") else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
