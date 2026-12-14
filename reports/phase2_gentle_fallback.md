# Phase 2: gentle fallback — Nutrition5k TRAIN plates only (2026-12-14)

Model best_n5k_25_clean.pt, area method, agnostic NMS on, same area calibration (data/area_calibration_25_clean.json).
Old = pipeline_config_25_clean_agn.yaml; Gentle = pipeline_config_25_clean_gentle.yaml (mass.gentle_fallback: true). Test plates not looked at.

Gentle rule (pipeline/predict.py decide_masses): a box with < 50 mask pixels is a duplicate (0 g) when the same food is
measured elsewhere, and only one such box per unmeasured food gets a standard serving; a measured piece below 0.1x serving
keeps its grams (was: replaced by a full serving). Above 5x serving still falls back. Cause found by drawing the 8 worst
train plates: 25 empty broccoli boxes x 156 g on one plate; small potato pieces replaced by 315 g servings.

Split: the 40 plates held out of YOLO fine-tuning (seed 42) vs the other 230. g/cm2 was fitted on all 270 train plates, so
absolute numbers are optimistic; the old/gentle difference is what matters. No rule numbers were tuned.

| 230 fit plates | Old fallback | Gentle fallback |
|---|---|---|
| plates | 230.0 | 230.0 |
| median abs % err | 25.3 | 22.0 |
| mean abs % err | 67.7 | 33.4 |
| within ±25 % | 49.6 | 55.7 |
| plates >2x wrong | 29.0 | 11.0 |
| gram MAE | 90.8 | 39.3 |
| kcal MAE | 106.2 | 69.4 |
| kcal bias (+ = over) | 30.8 | -14.9 |
| fallback items | 92.0 | 10.0 |

| 40 YOLO-holdout plates | Old fallback | Gentle fallback |
|---|---|---|
| plates | 40.0 | 40.0 |
| median abs % err | 24.5 | 22.4 |
| mean abs % err | 50.3 | 37.1 |
| within ±25 % | 52.5 | 57.5 |
| plates >2x wrong | 4.0 | 2.0 |
| gram MAE | 52.6 | 35.2 |
| kcal MAE | 97.6 | 67.5 |
| kcal bias (+ = over) | 53.7 | 17.2 |
| fallback items | 9.0 | 1.0 |

plates where gentle is >5 points worse: 0

## needs_review flag (same run, gentle fallback on)

Flag rules (pipeline/predict.py review_flags): food on standard-serving fallback, or small measured portion kept, or camera
distance outside camera.review_distance_cm [18, 75] (never triggers on Nutrition5k: camera ~36 cm). Meal flag = any item flagged.

| 230 fit plates | Value |
|---|---|
| Plates flagged "please check" | 27 of 230 (12%) |
| Bad plates (gram error > 50%) | 37 |
| Bad plates that were flagged | 5 of 37 (14%) |
| Median gram error: flagged / not flagged | 20% / 23% |
| kcal MAE: flagged / not flagged | 101 / 65 |

| 40 YOLO-holdout plates | Value |
|---|---|
| Plates flagged "please check" | 7 of 40 (18%) |
| Bad plates (gram error > 50%) | 10 |
| Bad plates that were flagged | 3 of 10 (30%) |
| Median gram error: flagged / not flagged | 24% / 22% |
| kcal MAE: flagged / not flagged | 150 / 50 |

Remaining bad train plates (gram error > 50%, 47 of 270): Depth Anything distance ratio outside 2.0-2.65 on 21, tiny plates
(< 60 g real food) on 21, a missed food on 8, an extra food on 4 (a plate can have several). 37 over-estimated, 10 under.
The flag cannot see distance errors from one photo; a size reference (card) or measured height is needed (Phase 3).
