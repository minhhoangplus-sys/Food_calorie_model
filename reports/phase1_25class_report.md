# Phase 1: Step 5 pipeline switched to the 25-class YOLO (2026-12-09)

Everything below was produced by code in `pipeline/`; logs are in `logs_phase1/`. The 28-class setup still works:
`pipeline/configs/pipeline_config_28.yaml` (and `--config pipeline/configs/pipeline_config_28.yaml` on predict / eval / fit scripts).
`pipeline/pipeline_config.yaml` is now the 25-class config.

## 1. What changed (files)

New: `pipeline/configs/pipeline_config_28.yaml`, `pipeline/tools/remap_25.py`, `pipeline/config_utils.py`, `pipeline/tools/build_dataset_25.py`,
`pipeline/eval/eval_vfn_val_536.py`, `pipeline/eval/benchmark_latency.py`, `models/best_n5k_25.pt`, `models/model_meta_25.json`,
`data/area_calibration_25.json`, `data/density_calibration_25.json`, `../yolo_dataset_25/`, `data/nutrition5k/yolo25/`,
tests `test_remap_25.py`, `test_nutrition.py`, `test_predict_variants.py`, `test_build_dataset_25.py`, `test_finetune_lists.py`,
`test_config_utils.py`, `test_benchmark_latency.py` (+1 test in `test_n5k_data.py`).
Changed: `pipeline_config.yaml` (25c), `nutrition.py` (flat 28c and nested v2.0.0 auto-detected, `variants()`, `variant_kcals()`),
`predict.py` (`variants` list per item for chicken / red_meat, `--config`), `n5k_data.py` (`INGR_TO_CLASS_25`, `ingredient_map_for`,
`class_grams(d, map)`), `finetune_n5k.py` (`--weights --vfn --n5k --out --name --work`, 28c defaults unchanged),
`fit_area.py`, `calibrate_density.py`, `eval_nutrition5k.py` (`--config`, `--no-summary`), `eval_n5k_detection.py` (`--classes 25`).
Note (2026-12-11): the first-model gram files below (`step5_n5k_dishes_area25{,_pre}.csv`, `step5_n5k_summary_area25.md`)
were deleted; their key numbers are kept in `n5k_clean_labels_compare.md`. Current results: `step5_n5k_summary_area25clean.md`.

Reports produced: `step5_n5k_dishes_area25_pre.csv` (first run, no area calibration, only used for fitting on TRAIN rows),
`step5_n5k_dishes_area25.csv`, `step5_n5k_summary_area25.md`, `step5_n5k_detection_25.md`, `phase1_vfn_val536.md`, `phase1_latency_{cpu,gpu}.json`.
Output JSON: every item may now carry `variants` = [{variant, kcal_per_100g, kcal (for the item's grams), standard_serving_g, density_g_per_cm3}]; no field removed.
Note: `volume_ms` in `timings_ms` is the grams/kcal stage (area or volume).

## 2. Dataset checks (`yolo_dataset_25`, `data/nutrition5k/yolo25`)

Images are hard links (no extra disk). Counts equal the teammate's `dataset_stats_25.csv`, including all 25 per-class image/box counts
for train, val and test (0 mismatches).

| Split | Images | Boxes | Teammate |
|---|---|---|---|
| train | 3576 | 4743 | 3576 / 4743 |
| val (11 val/test duplicates dropped) | 536 | 734 | 536 / 734 |
| test (labels remapped only, never scored) | 1016 | 1368 | 1016 / 1368 |
| N5k train (OWLv2 boxes) | 270 | 363 | - |
| N5k test (team boxes) | 49 | 68 | - |

## 3. Fine-tune (`models/best_v1_25class.pt` -> `models/best_n5k_25.pt`)

Same recipe as 28c: 30 epochs, N5k train x4, 40 N5k train plates held out for val (same seed, same plates), lr0/2, patience 10.
Log `logs_phase1/finetune_25.log`, run `runs/finetune/n5k_25`. Val set during training = VFN val 536 + 40 N5k train plates.

## 4. VFN val, same 536 images (734 boxes), conf 0.001 mAP as in earlier reports

| Model | Classes | mAP50-95 | mAP50 | P | R |
|---|---|---|---|---|---|
| best.pt | 28 | 0.4729 | 0.6495 | 0.6821 | 0.5909 |
| best_n5k.pt | 28 | 0.4693 | 0.6452 | 0.6973 | 0.5684 |
| best_v1_25class.pt | 25 | 0.5036 | 0.7032 | 0.7097 | 0.6292 |
| best_n5k_25.pt | 25 | 0.5068 | 0.7014 | 0.7380 | 0.6230 |

Nothing was forgotten by the overhead fine-tune (25c: mAP50-95 +0.003, mAP50 -0.002). The teammate reports 0.5069 / 0.7056 for
best_v1_25class.pt; our re-run gives 0.5036 / 0.7032 (small evaluation-setting difference, not investigated).
25-class vs 28-class mAP is NOT apples-to-apples: the merged look-alike meats were the hardest classes, so the 25c number is higher partly by construction.

## 5. Area re-fit (Nutrition5k TRAIN plates only, every food boxed, min-n 8)

236 plates / 279 portions. `da_distance_ratio` 2.304 (28c: 2.3), `default_thickness_cm` 0.745 (28c: 0.764).

| Food | g/cm2 (n) 25c | 28c (n) |
|---|---|---|
| bacon | 0.192 (42) | 0.1937 (43) |
| baked_potato | 0.7532 (21) | 0.7472 (22) |
| broccoli | 0.4946 (38) | 0.4893 (37) |
| carrot | 0.497 (49) | 0.497 (49) |
| **chicken** (new, merged) | 0.8618 (9) | chicken_breast 0.9292 (10) |
| green_beans | 0.3623 (9) | 0.3515 (10) |
| pizza | 0.4634 (74) | 0.4619 (73) |
| **red_meat** (new, merged) | 0.6585 (8) | not fitted (steak etc. < 8) |
| white_rice | 0.633 (17) | 0.6324 (17) |

9 foods learned; chicken (n=9) and red_meat (n=8) are barely above the min-n 8, so treat them as weak. The other 16 classes use density x 0.745 cm (a guess).
Density factors for the volume method (`density_calibration_25.json`), refit on TRAIN single-food plates from the same CSV (all foods refit, not renamed):
bacon 0.31 (40), baked_potato 0.643 (17), broccoli 0.44 (22), carrot 1.02 (39), green_beans 1.175 (8), pizza 0.521 (64).
Old 28c: 0.331, 0.678, 0.481, 0.859, 1.262, 0.475. chicken and red_meat have fewer than 8 single-food detected train plates, so no factor (1.0).

## 6. Nutrition5k TEST, 49 plates (scored once with the final 25c app; conf 0.15 from model_meta_25)

Detection on N5k test (team boxes remapped, conf 0.001 mAP): best_v1_25class 0.3573 / 0.6173 (mAP50-95 / mAP50) -> best_n5k_25 **0.7217 / 0.8276**, P 0.8269, R 0.8008
(28c: best.pt 0.3509 -> best_n5k.pt 0.5909; the 25c number is higher partly because merged classes are easier).

| Grams / kcal on 49 test plates | 28c app (conf 0.25) | 25c app (conf 0.15) |
|---|---|---|
| Median abs % grams error, all plates | 31% | 40% |
| Median abs % error, plates with every food boxed | 26% (n=37) | 27% (n=38) |
| Within +-25% (all plates) | 43% | 39% |
| kcal MAE (true mean 187) | 101 | 119 |
| Fallback rate | 20% of 71 items | 20% of 82 items |
| Area, true camera distance (best case), median abs / within 25% | 25% / 51% | 24% / 55% |
| Photos with >=1 box | 47/49 | 48/49 |
| Share of true foods boxed | 82% | 84% |
| Plates with every food boxed | 37 | 38 |

Reading: with true distance the 25c app is at least as good (24% vs 25%), and on fully detected plates it is the same. The all-plate loss comes with the lower
conf (0.15 gives 82 vs 71 items, more false boxes counted as food) and the weak merged-group g/cm2 values. I did not test conf 0.25 on the test plates
(that would be a second look at test). Only 49 plates, so differences of a few points are within noise.
Per-food detection rate over all 319 plates (25c / 28c): pizza 100/100, carrot 97/97, broccoli 90/90, bacon 98/100, white_rice 59/62, baked_potato 90/93,
green_beans 71/76, avocado 83/100 (n=6), chicken 47 (n=38; 28c chicken_breast 47 n=32, chicken_thigh 0 n=6), red_meat 74 (n=27; 28c steak 75 n=20, pork_chop 14 n=7).

## 7. End-to-end latency (YOLO + MobileSAM + Depth Anything + area mass), 20 N5k TRAIN images, 2 warm-up runs, ms

CPU: AMD Ryzen 7 8745H (8 cores / 16 threads), torch threads 8, CUDA hidden. One of the 20 images has no detection, so SAM/depth n=19.

| Stage | CPU mean / median / p95 | GPU (RTX 4060 Laptop) mean / median / p95 |
|---|---|---|
| YOLO | 20.8 / 20.9 / 25.7 | 6.8 / 6.7 / 8.0 |
| MobileSAM | 692.9 / 688.7 / 738.4 | 45.5 / 45.1 / 48.3 |
| Depth Anything | 400.0 / 396.4 / 423.2 | 51.2 / 51.2 / 55.6 |
| Area mass | 0.7 / 0.5 / 1.3 | 0.6 / 0.5 / 0.9 |
| **Total** | **1065.7 / 1114.0 / 1176.4** | **105.4 / 111.3 / 115.2** |

On CPU MobileSAM is the bottleneck, not YOLO. Models are already loaded (load time excluded), 640x480 images.

## 8. NOT verified

- Phone photos (the 2.3 distance ratio is from one fixed overhead camera).
- 16 of 25 classes use the default-thickness guess (no learned g/cm2): avocado, baked_beans, cabbage, cheese_burger, chicken_tender, chips, french_fries, fried_egg,
  fried_rice, hash_brown, mashed_potatoes, pancake, pasta, shrimp, waffle, yeast_bread. 11 of them have no plate at all in the 319-plate N5k subset
  (baked_beans, cabbage, cheese_burger, chicken_tender, chips, french_fries, fried_egg, mashed_potatoes, pancake, pasta, shrimp); avocado, fried_rice, hash_brown, waffle, yeast_bread have 1-6 plates.
- chicken and red_meat g/cm2 rest on 9 and 8 plates; their kcal is the average of their variants (chicken_breast 165, chicken_thigh 232 kcal/100 g; red_meat variants differ too).
  The user must pick a variant for exact kcal (the `variants` list gives it).
- VFN test split was not used for scoring. N5k test 49 plates is a small sample; conf 0.15 vs 0.25 effect not isolated.
- CPU latency is on one machine; mobile CPUs will be slower.
