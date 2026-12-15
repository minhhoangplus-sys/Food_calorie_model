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

## Phase 2 finishing fixes (2026-12-15)

Reviewed against the Phase 2 list in the plan (`LO_TRINH_SAU_YOLO_GIAI_THICHv1.html`) and a teammate's code check.

| Change | Why |
|---|---|
| Duplicate boxes never get `needs_review`, even with an odd camera distance | code and ICT note disagreed |
| No camera distance → one standard serving per food, other boxes of that food are `duplicate` | 5 ghost boxes would each get a serving again |
| Grams above 5× serving → Large (1.5× serving) instead of Standard (plan item) | gentle mode only |
| Food whose g/cm² is a guess (`g_per_cm2_source: thickness`, 16 foods) → `needs_review` | user should check guessed grams |

Effect on Nutrition5k TRAIN plates (CSV `step5_n5k_dishes_area25clean_gentle2.csv`): grams changed on 1 plate
(bacon 91 g true: 24 g → 37 g, Large clamp). 40 check plates unchanged (kcal MAE 67.5). 230 fit plates: kcal MAE 69.4 → 69.1;
flagged plates 27 → 35 (the 8 new ones contain a guessed food); flagged kcal MAE 85 vs 66 not flagged.

### Per-food thickness for the 16 guessed foods: tested, NOT adopted

Plan idea: replace the shared thickness (0.712 cm) with a typical height per food (burger ~5 cm, fries ~2.5 cm, ...).

1. Leave-one-out on the 9 foods with weighed plates (guess each food's g/cm² from the other 8):
   shared thickness × table density is off by a median **13%**; a per-food rule of thumb
   (serving ÷ typical top area, scaled on the other foods) is off by **26%**. Exception: bacon (+223%, very thin).
   Real heights do not transfer: chicken/red meat ~1.5–2 cm tall act like 0.65–0.74 cm in the fitted numbers.
2. VFN **val** photos (536, hand labels used only to keep foods that are really there; 356 items):
   app grams ÷ standard serving, per food, relative to the 9 measured foods. Guessed foods: 0.6–1.6×; measured foods: 0.4–2.6×.
   No guessed food is 3–7× too low; cheese_burger is 1.3× (a 5 cm thickness would make it ~9× a serving).
   → Keep the shared thickness; flag guessed foods instead.
3. Side finding for Phase 3: on VFN val photos **every** food comes out at a median **2.3× a standard serving**
   (measured foods too). Either VFN portions are large or the Nutrition5k distance ratio (2.312) does not fit
   close-up photos. The phone pilot with weighed meals must check this.

Not verified: VFN has no grams, so (2) assumes a typical VFN photo shows about one serving.

### How independent are these numbers? (read before quoting them)

All Phase 2 numbers are on Nutrition5k TRAIN plates, which the app has partly learned from:

| Plates | YOLO trained on them | Picked the YOLO checkpoint | Used to fit grams-per-cm² |
|---|---|---|---|
| 230 fit plates | yes | no | yes |
| 40 check plates | no | yes (YOLO val set) | yes |
| 49 test plates | no | no | no (locked until Phase 4) |

- Before/after comparisons are fair: same plates, same model and calibration, only the Phase 2 rule changed.
- Absolute numbers (e.g. kcal MAE 67.5) are optimistic. The only unseen score is the 49 test plates
  (before Phase 2: median 31%, kcal MAE 114), to be re-scored once in Phase 4.
