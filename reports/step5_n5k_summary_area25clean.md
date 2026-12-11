# Step 5 on Nutrition5k — results

Dishes: 319 (train 270, test 49). Config: pipeline_config_25_clean.yaml. Truth = weighed grams of the plate's foods that map to our 25 classes.
Foods YOLO missed count as 0 g. Test numbers are scored once, after tuning on train.

## Tuned on train (plates where YOLO boxed every true food)
- Train plates used: 249. Best plate distance for Depth Anything: **25 cm** (shipped 40 cm).
- True-depth grams ÷ weighed grams (median): 1.79. If all of that were focal length, FoV would be 54.8° (spec 69.4°); it also contains plate-level and density error, so treat it as an upper bound, not a measured FoV.

## TEST: 49 dishes

- YOLO put ≥1 box on 49/49 photos; share of true foods boxed: 91%; every food boxed on 42 plates.
- Depth Anything plate distance ÷ true distance: median 2.36 (IQR 2.12–2.50); true plate distance median 35.8 cm.

| All plates | Error vs weighed |
|---|---|
| Volume: true depth (sensor) | median abs 77% · mean abs 128% · median signed +57% · MAE 126 g · within ±25%: 18% |
| Volume: true depth + density calibration | median abs 36% · mean abs 61% · median signed -1% · MAE 78 g · within ±25%: 33% |
| Volume: Depth Anything + 30 cm + calibration (tuned) | median abs 82% · mean abs 83% · median signed -71% · MAE 78 g · within ±25%: 10% |
| **Old app: volume method** (40 cm, calibration, fallback) | median abs 89% · mean abs 156% · median signed +77% · MAE 115 g · within ±25%: 16% |
| Area: true camera distance (best case for area) | median abs 20% · mean abs 34% · median signed -4% · MAE 27 g · within ±25%: 67% |
| **New app: area method** (Depth Anything distance ÷ 2.312, fallback) | median abs 31% · mean abs 76% · median signed +8% · MAE 76 g · within ±25%: 41% |

| Only plates with every food boxed (42) | Error vs weighed |
|---|---|
| Volume: true depth (sensor) | median abs 69% · mean abs 136% · median signed +57% · MAE 128 g · within ±25%: 19% |
| Volume: true depth + density calibration | median abs 35% · mean abs 58% · median signed +1% · MAE 71 g · within ±25%: 36% |
| Volume: Depth Anything + 30 cm + calibration (tuned) | median abs 77% · mean abs 83% · median signed -70% · MAE 70 g · within ±25%: 10% |
| **Old app: volume method** (40 cm, calibration, fallback) | median abs 80% · mean abs 153% · median signed +58% · MAE 76 g · within ±25%: 19% |
| Area: true camera distance (best case for area) | median abs 21% · mean abs 33% · median signed -4% · MAE 23 g · within ±25%: 69% |
| **New app: area method** (Depth Anything distance ÷ 2.312, fallback) | median abs 26% · mean abs 65% · median signed +7% · MAE 44 g · within ±25%: 45% |

- Old app (volume): kcal MAE 168 kcal (true mean 187); fallback 58% of 79 items.
- New app (area): kcal MAE 114 kcal (true mean 187); fallback 24% of 79 items.
- kcal is rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.

## TRAIN (reference): 270 dishes

- YOLO put ≥1 box on 270/270 photos; share of true foods boxed: 96%; every food boxed on 249 plates.
- Depth Anything plate distance ÷ true distance: median 2.32 (IQR 2.15–2.47); true plate distance median 35.8 cm.

| All plates | Error vs weighed |
|---|---|
| Volume: true depth (sensor) | median abs 85% · mean abs 132% · median signed +78% · MAE 114 g · within ±25%: 19% |
| Volume: true depth + density calibration | median abs 25% · mean abs 52% · median signed +5% · MAE 63 g · within ±25%: 50% |
| Volume: Depth Anything + 30 cm + calibration (tuned) | median abs 64% · mean abs 71% · median signed -47% · MAE 75 g · within ±25%: 21% |
| **Old app: volume method** (40 cm, calibration, fallback) | median abs 89% · mean abs 146% · median signed +86% · MAE 138 g · within ±25%: 15% |
| Area: true camera distance (best case for area) | median abs 13% · mean abs 21% · median signed +2% · MAE 27 g · within ±25%: 77% |
| **New app: area method** (Depth Anything distance ÷ 2.312, fallback) | median abs 25% · mean abs 66% · median signed +6% · MAE 86 g · within ±25%: 50% |

| Only plates with every food boxed (249) | Error vs weighed |
|---|---|
| Volume: true depth (sensor) | median abs 85% · mean abs 136% · median signed +79% · MAE 113 g · within ±25%: 18% |
| Volume: true depth + density calibration | median abs 24% · mean abs 52% · median signed +5% · MAE 62 g · within ±25%: 51% |
| Volume: Depth Anything + 30 cm + calibration (tuned) | median abs 63% · mean abs 72% · median signed -42% · MAE 72 g · within ±25%: 22% |
| **Old app: volume method** (40 cm, calibration, fallback) | median abs 89% · mean abs 148% · median signed +88% · MAE 133 g · within ±25%: 15% |
| Area: true camera distance (best case for area) | median abs 13% · mean abs 21% · median signed +2% · MAE 27 g · within ±25%: 78% |
| **New app: area method** (Depth Anything distance ÷ 2.312, fallback) | median abs 24% · mean abs 65% · median signed +6% · MAE 82 g · within ±25%: 52% |

- Old app (volume): kcal MAE 186 kcal (true mean 178); fallback 44% of 443 items.
- New app (area): kcal MAE 110 kcal (true mean 178); fallback 24% of 443 items.
- kcal is rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.

## Check: does the plate ring explain the true-depth over-estimate?

Hypothesis (from code review): when a box covers the whole plate, the ring used for the plate level lands on the table, so the plate is counted as food. If true, big boxes should over-estimate more. Compare:

| Plates with every food boxed | Plates | True-depth error |
|---|---|---|
| largest box < 30% of photo | 270 | median abs 82% · mean abs 123% · median signed +78% · MAE 79 g · within ±25%: 19% |
| largest box ≥ 30% of photo | 21 | median abs 64% · mean abs 305% · median signed +64% · MAE 575 g · within ±25%: 14% |

## Detection rate per food (all 319 plates)

pizza 99% (n=104), carrot 98% (n=61), broccoli 90% (n=58), bacon 96% (n=54), white_rice 51% (n=39), chicken 89% (n=38), baked_potato 93% (n=29), red_meat 93% (n=27), green_beans 76% (n=17), avocado 100% (n=6), yeast_bread 100% (n=2), hash_brown 100% (n=2), waffle 100% (n=1), fried_rice 0% (n=1)
