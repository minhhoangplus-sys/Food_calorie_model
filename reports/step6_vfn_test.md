# Step 6 — frozen detector on VFN TEST (1016 photos, 25 classes)

Model `best_n5k_25_clean.pt` (app default). VFN has no grams: this scores **finding foods** only.

## 1. Detection (Ultralytics val: all confidences, IoU 0.7, imgsz 640)

| Photos | Count | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| All | 1016 | 0.762 | 0.562 | 0.647 | **0.455** |
| Multi-item (2+ true boxes) | 209 | 0.497 | 0.456 | 0.463 | **0.290** |
| – of which 2+ different foods | 133 | 0.577 | 0.420 | 0.466 | **0.295** |
| – of which 2+ boxes of one food | 76 | 0.557 | 0.456 | 0.536 | **0.365** |
| Single-item | 807 | 0.774 | 0.700 | 0.762 | **0.564** |

Per food, mAP50-95 (lowest first): shrimp 0.19, bacon 0.23, carrot 0.33, hash_brown 0.33, white_rice 0.33, cabbage 0.36, baked_potato 0.37, chicken 0.38, chicken_tender 0.39, broccoli 0.41, fried_egg 0.43, green_beans 0.44, avocado 0.45, red_meat 0.47, chips 0.52, french_fries 0.52, pancake 0.53, yeast_bread 0.53, waffle 0.54, mashed_potatoes 0.56, baked_beans 0.57, pasta 0.60, fried_rice 0.61, cheese_burger 0.62, pizza 0.66

## 2. At the app's settings (confidence ≥ 0.15, agnostic NMS, IoU 0.7; match IoU ≥ 0.5)

- True boxes 1368, app boxes 1511: right 887, wrong name 236, missed 245, extra 388.
- **Corrections per photo** (add missed + delete extra + rename wrong): mean **0.86**; photos needing none: 54%.
- Recall of small foods (< 5% of the photo): 17% of 52 vs larger foods 67% of 1316.
- **kcal error from detection alone** (every box = its standard serving): mean 114 kcal per photo (true standard-serving kcal mean 295); median 0; photos with 0 kcal error 55%. Not the real weight error.

| Photo type | Photos | Corrections / photo | kcal error / photo |
|---|---|---|---|
| single | 807 | 0.54 | 81 kcal |
| multi_class | 133 | 2.20 | 242 kcal |
| same_class | 76 | 1.88 | 236 kcal |

Most common wrong names (true → app, count): chicken → red_meat 22, red_meat → chicken 13, chicken → chicken_tender 7, hash_brown → chicken 7, pasta → cabbage 5, red_meat → bacon 4, bacon → red_meat 4, baked_potato → chips 4, chicken_tender → red_meat 3, white_rice → fried_rice 3

| Food | True boxes | Found with right name | App boxes |
|---|---|---|---|
| shrimp | 37 | 27% | 27 |
| bacon | 28 | 29% | 31 |
| carrot | 24 | 33% | 13 |
| hash_brown | 40 | 42% | 35 |
| chicken | 120 | 49% | 110 |
| cabbage | 44 | 55% | 48 |
| green_beans | 38 | 55% | 36 |
| chicken_tender | 59 | 58% | 64 |
| white_rice | 36 | 58% | 45 |
| avocado | 37 | 59% | 40 |
| broccoli | 50 | 62% | 74 |
| fried_egg | 38 | 63% | 45 |
| baked_potato | 72 | 64% | 96 |
| yeast_bread | 44 | 66% | 53 |
| pizza | 33 | 73% | 29 |
| red_meat | 182 | 73% | 227 |
| baked_beans | 34 | 74% | 37 |
| pancake | 27 | 74% | 30 |
| pasta | 103 | 75% | 105 |
| waffle | 32 | 75% | 29 |
| french_fries | 37 | 76% | 34 |
| mashed_potatoes | 58 | 76% | 62 |
| chips | 90 | 77% | 114 |
| fried_rice | 76 | 83% | 84 |
| cheese_burger | 29 | 90% | 43 |

Confusion matrix (all confidences, Ultralytics): `runs/step6/test_all/` (git-ignored).
