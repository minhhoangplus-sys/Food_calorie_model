# Step 6 — final one-time score on the VFN test split (2026-12-21)

The detector was frozen first: `models/best_n5k_25_clean.pt` with the app settings of commit `7b5619f`
(25 classes, confidence ≥ 0.15, agnostic NMS, IoU 0.7). The 1,016 VFN test photos had never been used for training,
tuning or model choice (all choices were made on VFN val). They were scored **once** with
`pipeline/eval/step6_vfn_test.py --split test` (the script refuses a second run). The script was first checked on
VFN val, where it reproduced the known mAP50-95 (0.500 vs 0.501 in Phase 1).

VFN has no weights, so this step measures **finding and naming foods only**. Grams/kcal against weighed food are in
Phase 4 (`reports/phase4_final_n5k.md`). Full tables: `reports/step6_vfn_test.md`; per photo: `reports/step6_vfn_test.csv`;
confusion matrix: `reports/step6/vfn_test_confusion_matrix_normalized.png`.

## 1. Detection (VFN test, 1,016 photos, 1,368 true boxes)

| Photos | Count | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **All** | 1016 | 0.762 | 0.562 | 0.647 | **0.455** |
| Single food | 807 | 0.774 | 0.700 | 0.762 | 0.564 |
| 2+ different foods | 133 | 0.577 | 0.420 | 0.466 | 0.295 |
| 2+ boxes of the same food | 76 | 0.557 | 0.456 | 0.536 | 0.365 |

- Test is a bit lower than val (0.455 vs 0.500 mAP50-95): val was used to pick the model, epochs and cut-off, so val is
  slightly optimistic. This gap is the honest number.
- Photos with several foods are much harder (0.29–0.37 vs 0.56 for one food).
- Hardest foods (mAP50-95): shrimp 0.19, bacon 0.23, carrot 0.33, hash brown 0.33, white rice 0.33. Best: pizza 0.66,
  cheese burger 0.62, fried rice 0.61, pasta 0.60.

## 2. What a user would see (app settings)

Matching app boxes to true boxes (overlap ≥ 0.5): 887 right, 236 wrong name, 245 missed, 388 extra.

| Photo type | Photos | Corrections per photo | kcal error per photo (detection only) |
|---|---|---|---|
| Single food | 807 | 0.54 | 81 kcal |
| 2+ different foods | 133 | 2.20 | 242 kcal |
| 2+ boxes of one food | 76 | 1.88 | 236 kcal |
| **All** | 1016 | **0.86** | **114 kcal** (true mean 295) |

- **Corrections** = foods to add + extra boxes to delete + names to change. 54% of photos need no correction.
- **kcal error from detection alone**: every box gets its standard serving, so this shows only the cost of wrong,
  missing or extra foods, not the weight error (plan Step 6). Median 0: half the photos are exactly right.
- Most common wrong names: chicken → red meat (22), red meat → chicken (13), chicken → chicken tender (7),
  hash brown → chicken (7): cooked meats still look alike.
- Small foods (< 5% of the photo) are mostly missed: found 17% of 52, vs 67% of larger foods.

## Limits

- One dataset (VFN: American food photos), 25 classes. One run, so no error bars.
- The app shows every box to the user, flags boxes below confidence 0.6, and lets the user add, delete or rename foods;
  the correction counts above are what that screen has to handle.
- For scale only (different classes and setup): the VFN paper's Faster R-CNN reached mAP50 0.401 on all 82 VFN classes.
