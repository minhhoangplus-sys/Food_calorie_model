# Nutrition5k train labels: original vs cleaned (25 classes)

Date: 2026-12-11. Both models use the same recipe (`pipeline/eval/finetune_n5k.py`, start `models/best_v1_25class.pt`,
VFN train 3,576 + N5k train 230 x4, val VFN 536 + the same 40 N5k holdout plates, 30 epochs, seed 42).
The only difference is the N5k train labels.

| Model | N5k train labels |
|---|---|
| `best_n5k_25.pt` (Phase 1) | OWLv2 auto-boxes as committed: 14 empty files + 25 plates with missing foods |
| `best_n5k_25_clean.pt` | 231 complete OWLv2 plates + 13 empty plates redrawn by a teammate (1 class fixed: baked_beans -> green_beans) + 26 plates hand-fixed by the team (`data/nutrition5k/yolo/n5k_train_fix_reviewed.json`, 61 boxes) |

Clean labels are now `data/nutrition5k/yolo/train/labels` (28c ids); the 25c copy (`data/nutrition5k/yolo25/`) is rebuilt with `pipeline/tools/build_dataset_25.py`.
The original OWLv2 labels are in git history (commit b21440c).
Labelling rules used: one box per food per plate; foods mixed through another (rice grains on steak, chopped broccoli
in a chicken salad) get no separate box — the pile is boxed as the main food by weight; invisible small amounts are not boxed.

## Results

| Model | Data | mAP50-95 | mAP50 | P | R |
|---|---|---|---|---|---|
| best_n5k_25.pt | N5k test (49 plates, 68 boxes) | 0.7217 | 0.8276 | 0.8269 | 0.8008 |
| best_n5k_25_clean.pt | N5k test (49 plates, 68 boxes) | **0.7929** | 0.8926 | 0.9082 | 0.7991 |
| best_n5k_25.pt | VFN val (536 imgs) | 0.5068 | 0.7014 | 0.7380 | 0.6230 |
| best_n5k_25_clean.pt | VFN val (536 imgs) | 0.5005 | 0.6934 | 0.7126 | 0.6364 |

N5k test per class (P / R / mAP50-95), with number of test boxes:

| Class | boxes | best_n5k_25.pt | best_n5k_25_clean.pt |
|---|---|---|---|
| bacon | 11 | 0.99 / 1.00 / 0.943 | 1.00 / 0.78 / 0.934 |
| baked_potato | 2 | 0.63 / 1.00 / 0.597 | 0.72 / 1.00 / 0.895 |
| broccoli | 18 | 0.70 / 0.39 / 0.386 | 0.91 / 0.33 / 0.343 |
| carrot | 6 | 0.82 / 0.77 / 0.807 | 0.82 / 0.74 / 0.793 |
| chicken | 10 | 1.00 / 0.22 / 0.404 | 1.00 / 0.55 / 0.624 |
| green_beans | 3 | 0.91 / 1.00 / 0.797 | 0.98 / 1.00 / 0.852 |
| pizza | 12 | 0.92 / 0.96 / 0.927 | 1.00 / 0.92 / 0.925 |
| red_meat | 3 | 0.84 / 0.67 / 0.714 | 0.98 / 0.67 / 0.871 |
| white_rice | 2 | 0.80 / 1.00 / 0.746 | 0.95 / 1.00 / 0.795 |
| yeast_bread | 1 | 0.65 / 1.00 / 0.895 | 0.72 / 1.00 / 0.895 |

## Notes / not covered
- N5k test is small (68 boxes); per-class numbers with 1-3 boxes are noise. Chicken (10 boxes) and the overall
  +0.07 mAP50-95 are the meaningful changes. Broccoli recall (18 boxes) is still weak.
- VFN val drop of 0.006 is small but slightly larger than the ~0.003 seen when re-scoring the same model; treat it as
  "about the same, maybe a hair lower". Still above the un-fine-tuned 25c model (0.5036).
- Nothing committed.

## Grams / kcal on the 49 N5k test plates (area method, end to end)

Config `pipeline/configs/pipeline_config_25_clean.yaml`; area calibration refit on TRAIN only (`data/area_calibration_25_clean.json`,
249 plates / 299 portions). Full report: `reports/step5_n5k_summary_area25clean.md`.

| Test, 49 plates | 28c app (best_n5k.pt) | 25c Phase 1 (best_n5k_25.pt) | 25c clean (best_n5k_25_clean.pt) |
|---|---|---|---|
| True foods boxed | 82% | 84% | **91%** |
| Plates with every food boxed | 37 | 38 | **42** |
| Median abs gram error (all plates) | 31% | 40% | **31%** |
| Median abs error, fully boxed plates | 26% | 27% | 26% |
| Within ±25% | 43% | 39% | 41% |
| kcal MAE (true mean 187) | **101** | 119 | 114 |
| Fallback items | 20% of 71 | 20% of 82 | 24% of 79 |
| Best case (true camera distance): median / within ±25% | 25% / 51% | 24% / 55% | **20% / 67%** |

Refit changes worth noting: chicken 0.862 -> 0.740 g/cm2 (n 9 -> 19), **white_rice 0.633 -> 0.432 (n 17 -> 16)**,
da_distance_ratio 2.304 -> 2.312, default thickness 0.745 -> 0.712 cm. The rice drop is large and not yet explained.
Gaps of a few points on 49 plates are noise; the clear gain is in detection and in the true-distance best case.
