# Step 6 — frozen detector on VFN VAL (536 photos, 25 classes)

Model `best_n5k_25_clean.pt` (app default). VFN has no grams: this scores **finding foods** only.

## 1. Detection (Ultralytics val: all confidences, IoU 0.7, imgsz 640)

| Photos | Count | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| All | 536 | 0.713 | 0.636 | 0.693 | **0.500** |
| Multi-item (2+ true boxes) | 116 | 0.687 | 0.521 | 0.597 | **0.383** |
| – of which 2+ different foods | 65 | 0.661 | 0.500 | 0.579 | **0.362** |
| – of which 2+ boxes of one food | 51 | 0.739 | 0.563 | 0.664 | **0.460** |
| Single-item | 420 | 0.794 | 0.706 | 0.795 | **0.607** |

Per food, mAP50-95 (lowest first): carrot 0.21, bacon 0.24, hash_brown 0.32, yeast_bread 0.34, broccoli 0.36, french_fries 0.36, shrimp 0.37, chicken 0.42, baked_potato 0.42, cabbage 0.43, fried_egg 0.46, white_rice 0.50, chicken_tender 0.52, fried_rice 0.52, green_beans 0.53, red_meat 0.54, mashed_potatoes 0.56, pizza 0.61, chips 0.65, avocado 0.65, cheese_burger 0.67, pasta 0.67, pancake 0.68, baked_beans 0.69, waffle 0.76

## 2. At the app's settings (confidence ≥ 0.15, agnostic NMS, IoU 0.7; match IoU ≥ 0.5)

- True boxes 734, app boxes 795: right 477, wrong name 134, missed 123, extra 184.
- **Corrections per photo** (add missed + delete extra + rename wrong): mean **0.82**; photos needing none: 53%.
- Recall of small foods (< 5% of the photo): 8% of 25 vs larger foods 67% of 709.
- **kcal error from detection alone** (every box = its standard serving): mean 111 kcal per photo (true standard-serving kcal mean 302); median 0; photos with 0 kcal error 55%. Not the real weight error.

| Photo type | Photos | Corrections / photo | kcal error / photo |
|---|---|---|---|
| single | 420 | 0.55 | 77 kcal |
| multi_class | 65 | 1.83 | 241 kcal |
| same_class | 51 | 1.82 | 225 kcal |

Most common wrong names (true → app, count): chicken → red_meat 13, red_meat → chicken 6, shrimp → bacon 5, pasta → fried_rice 4, bacon → red_meat 3, red_meat → chips 3, chicken → yeast_bread 3, chicken_tender → red_meat 3, shrimp → carrot 3, bacon → baked_potato 3

| Food | True boxes | Found with right name | App boxes |
|---|---|---|---|
| shrimp | 22 | 27% | 10 |
| carrot | 21 | 29% | 18 |
| bacon | 21 | 43% | 26 |
| hash_brown | 24 | 46% | 19 |
| chicken | 62 | 50% | 65 |
| french_fries | 25 | 52% | 17 |
| yeast_bread | 19 | 53% | 28 |
| baked_potato | 32 | 56% | 34 |
| broccoli | 23 | 57% | 26 |
| cabbage | 14 | 57% | 21 |
| chicken_tender | 33 | 64% | 26 |
| mashed_potatoes | 33 | 67% | 34 |
| pasta | 48 | 69% | 42 |
| red_meat | 99 | 70% | 121 |
| pizza | 27 | 70% | 26 |
| fried_rice | 42 | 74% | 50 |
| green_beans | 17 | 76% | 15 |
| waffle | 13 | 77% | 12 |
| fried_egg | 32 | 78% | 43 |
| pancake | 15 | 80% | 14 |
| cheese_burger | 18 | 83% | 19 |
| chips | 42 | 86% | 56 |
| white_rice | 15 | 87% | 21 |
| avocado | 18 | 89% | 27 |
| baked_beans | 19 | 89% | 25 |

Confusion matrix (all confidences, Ultralytics): `runs/step6/val_all/` (git-ignored).
