# Agnostic NMS on/off — grams/kcal on Nutrition5k TRAIN plates only (2026-12-11)

Model best_n5k_25_clean.pt, area method, same area calibration (data/area_calibration_25_clean.json), conf 0.15, nms_iou 0.70.
Configs: pipeline_config_25_clean.yaml (off) vs pipeline_config_25_clean_agn.yaml (on). Test rows (49) were not looked at.
Script: train-only filter of reports/step5_n5k_dishes_area25clean{,_agn}.csv. Calibration was fitted on these train plates (off run), so absolute numbers are optimistic; the off/on difference is what matters.

| Train plates (270) | Off | On |
|---|---|---|
| plates | 270.0 | 270.0 |
| median_abs_% | 25.1 | 25.1 |
| mean_abs_% | 65.9 | 65.1 |
| within_25_% | 50.0 | 50.0 |
| gram_MAE | 86.1 | 85.1 |
| kcal_MAE | 109.6 | 104.9 |
| kcal_signed_mean | 39.5 | 34.2 |
| items | 443.0 | 437.0 |
| fallback_items | 107.0 | 101.0 |
| foods_boxed_% | 96.3 | 96.3 |
| all_boxed_plates | 249.0 | 249.0 |

plates where item count changed: 5
dish_1560888849 true baked_potato|chicken | off baked_potato|chicken 1757 kcal err | on baked_potato|chicken 1479
dish_1560889032 true carrot|chicken | off carrot|chicken|yeast_bread 25 kcal err | on carrot|chicken 70
dish_1563221519 true broccoli|chicken|pizza | off broccoli|chicken|pizza 533 kcal err | on broccoli|chicken|pizza 261
dish_1563222775 true pizza|red_meat|white_rice | off chicken|pizza|red_meat 323 kcal err | on pizza|red_meat 64
dish_1568404850 true fried_rice | off chicken|hash_brown|red_meat 667 kcal err | on red_meat 148
changed plates: on better 4 on worse 1
