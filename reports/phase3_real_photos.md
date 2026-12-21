# Phase 3 — real phone photos (2026-12-16 → 2026-12-19)

Status: **in progress**. Two fixes are done and committed (lens from EXIF, low-confidence flag). The tests below
showed two bigger problems that are **not solved yet**: the camera distance and grams-per-cm². The 49 Nutrition5k
test plates and the VFN test split were **not used**; everything here is train data or outside data.

Scripts: `experiments/phase3/` · result tables: `reports/phase3/` · Vietnamese brief for the team:
`docs/guides/phase3_van_de_cho_nhom_vi.md`.

## 1. Data

| Set | Phone / camera | What | Truth | Where |
|---|---|---|---|---|
| Friend 1 | Xiaomi Redmi 14C, EXIF 27 mm, 3072×4080 portrait | 33 photos of **7 weighed portions**: broccoli 45 g, carrot 50, carrot+broccoli 70, fries 65, fried egg 35, pizza 125, white rice 95; one plate, dark table | grams; bank card 8.6×5.4 cm in each photo → true camera height (median 30.3 cm) | local only (private photos, not in git) |
| SimpleFood45 | Samsung S22 Ultra, EXIF 23 mm, 4000×2252 | 120 photos: broccoli (4 florets 13–26 g), avocado (4 whole 190–243 g), pizza (40, no weight). Tilted, median 30° | printed checkerboard 4×3 inner corners, 1.2 cm → true camera pose | `data/simplefood45/` (HF `purdueviperlab/SimpleFood45`, CC BY-NC-ND 4.0, git-ignored) |
| FPB | RealSense colour camera, overhead | 366 top-down photos of 13 of our foods; labels have grams per item; checkerboard found in 165 | grams per item, checkerboard | `data/fpb/` (HF `issai/Food_Portion_Benchmark`, CC BY-NC 4.0, git-ignored) |
| VFN val | many | 536 photos | boxes | `../yolo_dataset_25` |

## 2. Fixes done (commit 3cbcb5f)

1. **Lens from the photo** (`pipeline/camera_lens.py`): focal px = `lens_mm_35 × hypot(w, h) / 43.27` from EXIF
   FocalLengthIn35mmFilm; else 70° across the LONG side (old code used the width → portrait areas ×1.8 too big).
   Friend photos: median gram error **100% → 31%**. Nutrition5k train: unchanged.
2. **Low-confidence flag** (`detection.review_conf: 0.6`): VFN val 536, food items (duplicates of the same food removed):

| cutoff | wrong-food items caught | right items flagged | photos with a flag |
|---|---|---|---|
| 0.5 | 47% | 9% | 23% |
| **0.6** | **58%** | **14%** | **29%** |
| 0.7 | 76% | 22% | 39% |

Friend photos: all 7 wrong foods flagged (bank card as avocado/yeast_bread, carrot as red_meat, fries as pasta, egg as rice).

## 3. Problem 1 — camera distance

Ratio = Depth Anything plate distance ÷ true distance, read at the same ring pixels the app uses. The app divides by **2.312** (fitted on Nutrition5k).

| Source | True distance | Depth Anything says | Ratio |
|---|---|---|---|
| Nutrition5k lab camera | 36 cm | ~83 cm | 2.31 |
| Redmi 14C (friend) | 30 cm | ~97 cm | 3.19 (2.64–4.02) |
| Samsung S22, pizza on a white plate | 35 cm | 122 cm | 3.4 |
| Samsung S22, avocado / broccoli on a black dotted board | 28–29 cm | 148–156 cm | 5.0–5.5 |

Within one food, correlation of Depth Anything's distance with the true distance is ≈ 0: it reacts to the scene, not
the distance. Same phone + same lens gives 3.4 to 5.5, so a per-phone or per-focal table would not fix it.

Distance used ÷ true (1.00 = perfect):

| Method | Samsung (111 photos) | Redmi (30–33 photos) | Notes |
|---|---|---|---|
| Depth Anything ÷ 2.312 (app today) | 2.15× (0% within ±15%) | 1.38× (3%) | ~0.2 s GPU |
| Apple Depth Pro (`apple/DepthPro-hf`), corrected with the real lens | 3.98× (0%) | 1.67× (0%) | 1.9 GB, ~1.1 s GPU, minutes on CPU, research licence → **dropped** |
| **Fixed 30 cm** (`camera.distance_source: fixed`) | **1.02× (73%)** | **0.99× (100%)** | friend happened to shoot at 30 cm; real users will vary |

## 4. Problem 2 — grams per cm² too low

Friend photos, 33 photos / 7 portions:

| Method | median gram error | signed | within ±25% |
|---|---|---|---|
| Depth Anything ÷ 2.312 | 31% | −4% | 48% |
| Depth Pro (estimated from its distance) | 37% | +25% | 45% |
| Fixed 30 cm | 58% | −58% | 12% |
| True distance (card) | 58% | −58% | 6% |

With the right size, grams come out ~2× too low: g/cm² from Nutrition5k is too low for these portions (needed: rice
~1.2 vs 0.432, broccoli ~1.18 vs 0.477, fries ~0.68 vs 0.32). Depth Anything's 31% only looks good because its
"too far" error (area ×1.9) cancels the low g/cm². Possible reasons (not checked): Nutrition5k food is spread thin,
home portions are piled; Nutrition5k photos are 640×480, so SAM masks are a bit too big → fitted g/cm² too low.

**Problems 1 and 2 must be fixed together**: fixed distance alone → grams ~2× too low; better g/cm² alone with Depth
Anything → grams ~2× too high.

### 4b. Update 2026-12-20 — main cause found: wrong Nutrition5k lens (fixed)

A teammate's review found that the Nutrition5k lens number was wrong. `N5K_FOV_DEG = 69.4°` is the RealSense
D435 colour spec for the **16:9** frame. Nutrition5k photos are 640×480 (4:3), a crop of that frame with the sides
cut off, so the real horizontal FoV is 2·atan(0.75·tan 34.7°) = **54.9°** (f ≈ 616 px instead of 462 px; public
readings of this camera at 640×480 give 608–617 px). Checked on a Nutrition5k photo: a round bowl measures 263 × 262 px,
so it is round (a squashed 16:9 frame would give width ÷ height ≈ 0.75).
Effect: every Nutrition5k area was (616/462)² = **1.78× too big**, so every fitted g/cm² and the default thickness were
1.78× too small. This was hidden on Nutrition5k because fitting and scoring used the same wrong f.

Fix: `pipeline/tools/n5k_data.py` now has 54.9° (+1 test), g/cm² refit on the **same 249 train plates** →
`data/area_calibration_25_clean_lensfix.json` (every value ×1.78; default thickness 0.712 → 1.266 cm; old file
kept). Script `experiments/phase3/lensfix_check.py`.

| Check | Result |
|---|---|
| Nutrition5k train, 270 plates, app grams old vs new | same (max difference 0.16%, 0 plates changed > 1%) |
| Friend photos, true distance (card) | median error 58% → **34%**, signed −58% → −26%, within ±25% 6% → 30% |
| Friend photos, fixed 30 cm | 58% → **36%**, signed −26%, within ±25% 12% → 27% |
| Friend photos, Depth Anything (app default) | 31% → **86%**, signed +66% (the old cancelling luck is gone) |

Per food, new g/cm², true distance: pizza +1%, carrot+broccoli 0%, fries −17%, carrot −26%, broccoli −28%,
rice −35%, **fried egg +128%** (thin food, uses the 1.27 cm default thickness; was +28%). 33 photos, 7 portions,
1 phone, 1 plate. Not yet checked on FPB. N5k test plates not used.

So most of Problem 2 was this bug. Left: rice and broccoli still ~30% low, fried egg far too high. **Problem 3 is now
sharper: the new g/cm² must not be used with Depth Anything distance** (86% error); it fits with a fixed or real distance.
**Decision 2026-12-21:** the app default (`pipeline_config.yaml`) is now `distance_source: fixed`, 30 cm, with the
lens-fixed g/cm² (`area_calibration_25_clean_lensfix.json`); Depth Anything is no longer loaded unless
`distance_source: depth_anything` or `--method volume` is used. Friend photos with the new default: median error 36%,
signed −26%, within ±25% 27% (33 photos). Chosen on these dev photos, before any test-set scoring.

## 5. Other findings

- Detection on friend photos: right food in 25/33; nothing found on carrot_04, carrot_05, pizza_04; carrot called
  red_meat in 3 photos; fried egg +29% even at the true scale.
- Card-as-ruler inside the app: tested (median −58% because of problem 2) and **not built** (decided 2026-12-19).
- FPB checkerboard found in 165/366 overhead photos: nuggets 29/42, mashed potato 22/44, fries 22/40, burger 21/40,
  beef cutlet 18/36, bread 17/35, pasta 16/36, eggs 9/36, pizza 9/19, **rice 2/24, chicken 0/8, beef 0/6**.

## 6. Next steps (proposed)

1. Measure g/cm² on FPB overhead photos (checkerboard → cm/px directly), fit on some portions, check on others and on the friend's 7 portions.
2. Then switch the app to fixed ~30 cm + new g/cm² (old method kept as a config option), re-check on all train data.
3. Replace the "odd distance" flag (useless with a fixed distance), e.g. a phone-tilt check from ICT.
4. ICT camera screen: "elbows on the table, phone straight down" + a "phone flat" light; test how consistent people are.
5. Phase 4 (49 test plates, once), Step 6 (VFN test, once), Step 7 (handover).
