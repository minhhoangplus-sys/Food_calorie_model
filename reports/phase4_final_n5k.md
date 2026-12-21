# Phase 4 — final one-time score on the 49 Nutrition5k test plates (2026-12-21)

The app was frozen first (commit `7b5619f`: 25-class clean YOLO11n, MobileSAM, area method with the lens-fixed
grams-per-cm², gentle fallback, "please check" flags, fixed camera distance). The 49 test plates had not been looked at
since Phase 1. They were scored **once** with `pipeline/eval/phase4_n5k.py --split test` (the script refuses a second
run). Full tables: `reports/phase4_n5k_test.md`, per plate: `reports/phase4_n5k_test.csv`.

**What the app was told about this camera** (the lab version of "phone lens from EXIF + hold the phone at 30 cm"):
- lens: the Nutrition5k RealSense colour camera at 640×480 → 54.9° (Phase 3 lens fix);
- distance: a fixed **35.8 cm** stand height for every plate = median true plate distance of the 270 **train** plates
  (middle half 35.5–36.0 cm), chosen before the test run.

Before the test run, the script was checked on the 270 train plates (`reports/phase4_n5k_train.md`). That dry run
found and fixed a column-name clash that had overwritten the truth (`tests/test_phase4.py` now guards it).

## Result (49 test plates, weighed grams)

| | Median gram error | Within ±25% | kcal mean abs error |
|---|---|---|---|
| **Final app (fixed stand height)** | **19%** | **61%** | **62 kcal** (true mean 187) |
| Best case: each plate's true distance | 18% | 69% | 56 kcal |
| Earlier app on the same plates (Phase 1: Depth Anything distance, old fallback) | 31% | 41% | 114 kcal |

- Foods named: 91% of the true foods; every food named on 42/49 plates (those 42: median error 18%).
- Fallback (standard serving): 1 of 70 food items.
- "Please check" flag on 8/49 plates: their kcal error averages **179 kcal vs 40 kcal** on the other 41 plates, so the
  flag points at the plates that really need checking.
- Per food (median signed gram error): pizza −9% (12), bacon −13% (11), chicken +10% (10), broccoli +25% (8),
  carrot −18% (6), green beans −17% (4), red meat +51% (3), white rice: 3 of 5 portions **missed** (YOLO's weakest food).

## What these numbers do and do not show

- **Lab conditions.** The camera was on a stand, so the true distance hardly varies (35.7 cm median) and the fixed
  distance is almost exact. On phones the user's hand height varies; on 33 weighed phone photos (1 phone, 7 portions,
  Phase 3) the same app gave **36%** median error, mostly too low (−26%).
- **Simple plates.** These plates were chosen because ≥90% of their weight is foods in our classes; they show 10 of our
  25 foods, 1–3 foods per plate, one cafeteria. 16 foods have no weighed data at all (their grams-per-cm² is a guess).
- **Small sample.** 49 plates; per-food numbers rest on 1–12 portions.
- Not comparable one-to-one with the Nutrition5k paper (its models predict kcal directly on all 5k dishes); for scale,
  its photo-only model has ~26% calorie error.
- Depth Anything was also run for comparison: 23% median error here, but only because its ÷2.312 correction was learned
  on this same camera; on phones it was 2.3–5.5× off (Phase 3), which is why the app does not use it.
- Food detection (mAP50-95 0.793 on these plates, Phase 1) is unchanged: the detector has not changed since.
