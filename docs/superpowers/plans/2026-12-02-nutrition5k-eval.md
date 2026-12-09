# Nutrition5k evaluation of Step 5 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how wrong the Step 5 pipeline's grams/kcal are on real, weighed Nutrition5k plates, and how much of that comes from Depth Anything.

**Architecture:** A downloader picks the 318 overhead dishes whose mass is ≥90% in our 28 classes. A small data module parses Nutrition5k metadata and depth. An eval script reuses `MealPredictor`'s loaded models and `volume_estimator` functions to compute grams per class three ways (true depth, Depth Anything + anchor A, full `predict()` output), tunes A on the official train split and scores the test split once.

**Tech Stack:** Python (`/home/tuan/code/myenv/bin/python`), numpy, scipy.ndimage, cv2, ultralytics, transformers, unittest.

**Spec:** `docs/superpowers/specs/2026-12-02-nutrition5k-eval-design.md`

## Global Constraints

- Run everything from `Food_calorie_model/`. Tests: `python -m unittest discover -s pipeline/tests -v`.
- Data goes in `data/nutrition5k/` (add to `.gitignore`); never commit images.
- Do not modify `predict.py`, `pipeline_config.yaml`, Steps 1–4 or the VFN test set.
- Tune only `assumed_plate_cm` over 30..45 step 1 on Nutrition5k `depth_train_ids`; evaluate `depth_test_ids` once with the chosen value.
- Nutrition5k raw depth unit: 1 m = 10,000 → `cm = raw / 100`; 0 = invalid.
- Nutrition5k camera: horizontal FoV 69.4° (RealSense spec), cross-checked by a fitted f on train.
- No git commits unless the user asks.

## Review Focus

- Invalid (0) depth pixels inside a food mask → must be filled, not counted as 0 cm (would create huge heights).
- RGB and depth of different shapes → resize depth to RGB with nearest neighbour and log it.
- Dish where YOLO finds nothing → counted as missed (estimate 0 g), not dropped from the error.
- Ingredient names with odd spacing/case → mapping matches after `strip().lower()`.
- Download interrupted → rerun skips files already present with non-zero size.

---

### Task 1: Data module + downloader

**Files:**
- Create: `pipeline/n5k_data.py`, `pipeline/n5k_download.py`
- Test: `pipeline/tests/test_n5k_data.py`
- Modify: `.gitignore` (add `data/nutrition5k/`)

**Interfaces:**
- Produces:
  - `INGR_TO_CLASS: dict[str, str]` — the mapping used in the overlap check (white rice→white_rice, chicken→chicken_breast, beef→steak, pork→pork_chop, roasted potatoes/potatoes→baked_potato, cheese/pepperoni pizza→pizza, …).
  - `@dataclass Dish(dish_id: str, total_kcal: float, total_mass: float, ingredients: list[tuple[str, float, float]])` (name, grams, kcal)
  - `parse_dish_line(line: str) -> Dish | None`
  - `class_grams(d: Dish) -> dict[str, float]` (summed grams per mapped class)
  - `mapped_fraction(d: Dish) -> float`
  - `load_depth_cm(path) -> np.ndarray` float32 cm, invalid pixels filled by nearest valid value (scipy `distance_transform_edt` indices)
  - `N5K_FOV_DEG = 69.4`
  - CLI `python pipeline/n5k_download.py` → `data/nutrition5k/{metadata/*.csv, dish_ids/depth_{train,test}_ids.txt, dishes/<id>/{rgb.png,depth_raw.png}, selected.csv}` where `selected.csv` has `dish_id,split,mapped_fraction`.

- [ ] **Step 1: Write failing tests** in `test_n5k_data.py`:
  - `parse_dish_line("dish_1,300,200,1,2,3,ingr_1,white rice,150,195,0,40,4,ingr_2,salt,1,0,0,0,0")` → `dish_id=="dish_1"`, 2 ingredients, `class_grams == {"white_rice": 150.0}`, `mapped_fraction == 0.75`.
  - `"  Cheese Pizza "` maps to `pizza`.
  - `parse_dish_line("bad")` is None.
  - `load_depth_cm` on a saved 16-bit PNG `[[3500, 0],[3600, 3700]]` → `[[35, 35],[36, 37]]` (0 filled by a neighbour, all values 35–37).
- [ ] **Step 2:** Run tests, expect ImportError.
- [ ] **Step 3:** Implement `n5k_data.py`, then `n5k_download.py` (urllib, base `https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/`, keep dishes in depth split ids with `mapped_fraction >= 0.9`, skip existing non-empty files).
- [ ] **Step 4:** Tests pass; run the downloader; expect ~318 dishes, ~190 MB; print counts per split and the RGB/depth shapes of the first dish.

### Task 2: Evaluation script

**Files:**
- Create: `pipeline/eval_nutrition5k.py`
- Test: `pipeline/tests/test_n5k_eval.py`

**Interfaces:**
- Consumes: Task 1 interfaces; `MealPredictor` (`.yolo`, `.segmenter`, `.depth`, `.table`, `.cfg`, `.predict`), `segmenter.expand_boxes/box_masks`, `predict._deduplicate`, `volume_estimator.plate_level/volume_cm3/focal_px`.
- Produces:
  - `grams_by_class(depth_cm, boxes, classes, masks, f_px, cfg, table) -> dict[str, float]` — raw volume (no plausibility fallback) × density, summed per class name.
  - `anchor_scale(depth_cm, boxes, masks, ring_px, plate_cm) -> float`
  - `dish_errors(true: dict[str, float], est: dict[str, float]) -> dict` with `true_g, est_g, abs_err_g, pct_err, recall` (recall = share of true classes with est > 0; missed classes count as 0 g).
  - CLI writes `reports/step5_n5k_dishes.csv` (one row per dish: split, depth ratio DA/true at plate, true_g, grams_truedepth, grams_da_A for A=30..45, pipeline_kcal, true_kcal, n_fallback, n_items, recall) and `reports/step5_n5k_summary.md`.

- [ ] **Step 1: Failing tests** in `test_n5k_eval.py` (synthetic, no models):
  - flat plate at 40 cm with a 5×5 cm × 2 cm block (same construction as `test_volume_math`), class density 1.0 → `grams_by_class` ≈ 50 g within 6%.
  - `anchor_scale` on that scene with plate_cm 20 → 0.5.
  - `dish_errors({"pizza":100,"carrot":50}, {"pizza":120})` → `true_g 150, est_g 120, abs_err_g 30, recall 0.5`.
- [ ] **Step 2:** Run, expect ImportError.
- [ ] **Step 3:** Implement. Per dish: read RGB (cv2), YOLO+SAM+dedupe exactly as `predict()` does; DA depth once; true depth via `load_depth_cm` (resize to RGB shape if needed); f = `focal_px(w, N5K_FOV_DEG)`. Depth ratio = DA plate level / true plate level (median over boxes; NaN if no boxes). Pipeline kcal = `mp.predict(path)` with `scale_anchor` "plate" and the default 40 cm (as shipped).
- [ ] **Step 4:** Tests pass.

### Task 3: Run, tune, summarise

- [ ] **Step 1:** Run `python pipeline/eval_nutrition5k.py` (background if > 2 min).
- [ ] **Step 2:** On train rows: pick A minimizing median |pct_err| of `grams_da_A`; fit f scale for true depth as `sqrt(median(grams_truedepth / true_g))` and report the implied FoV.
- [ ] **Step 3:** On test rows (once): report for true depth, DA + 40 cm, DA + chosen A, and the shipped pipeline: median and mean |pct err| of grams, MAE kcal, recall, fallback rate, DA/true depth ratio median and IQR. Write `step5_n5k_summary.md`.
- [ ] **Step 4:** Full unit-test suite passes (17 old + new).
