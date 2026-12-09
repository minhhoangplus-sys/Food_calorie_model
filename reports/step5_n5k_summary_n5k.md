# Step 5 on Nutrition5k — results

Dishes: 319 (train 270, test 49). Truth = weighed grams of the plate's foods that map to our 28 classes.
Foods YOLO missed count as 0 g. Test numbers are scored once, after tuning on train.

## Tuned on train (plates where YOLO boxed every true food)
- Train plates used: 238. Best plate distance for Depth Anything: **25 cm** (shipped 40 cm).
- True-depth grams ÷ weighed grams (median): 1.82. If all of that were focal length, FoV would be 54.4° (spec 69.4°); it also contains plate-level and density error, so treat it as an upper bound, not a measured FoV.

## TEST: 49 dishes

- YOLO put ≥1 box on 47/49 photos; share of true foods boxed: 82%; every food boxed on 37 plates.
- Depth Anything plate distance ÷ true distance: median 2.40 (IQR 2.13–2.50); true plate distance median 35.8 cm.

| All plates | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 70% · mean abs 120% · median signed +53% · MAE 80 g · within ±25%: 20% |
| Depth Anything + 40 cm (shipped) | median abs 100% · mean abs 261% · median signed -21% · MAE 147 g · within ±25%: 10% |
| Depth Anything + 25 cm (tuned) | median abs 89% · mean abs 88% · median signed -82% · MAE 76 g · within ±25%: 8% |
| True depth + density calibration | median abs 37% · mean abs 56% · median signed -19% · MAE 54 g · within ±25%: 33% |
| Depth Anything + 28 cm + calibration (tuned) | median abs 83% · mean abs 77% · median signed -83% · MAE 73 g · within ±25%: 14% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 100% · mean abs 144% · median signed +30% · MAE 90 g · within ±25%: 10% |

| Only plates with every food boxed (37) | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 70% · mean abs 132% · median signed +69% · MAE 55 g · within ±25%: 22% |
| Depth Anything + 40 cm (shipped) | median abs 100% · mean abs 314% · median signed +2% · MAE 132 g · within ±25%: 11% |
| Depth Anything + 25 cm (tuned) | median abs 87% · mean abs 90% · median signed -76% · MAE 50 g · within ±25%: 8% |
| True depth + density calibration | median abs 33% · mean abs 48% · median signed +0% · MAE 23 g · within ±25%: 41% |
| Depth Anything + 28 cm + calibration (tuned) | median abs 76% · mean abs 74% · median signed -74% · MAE 43 g · within ±25%: 19% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 80% · mean abs 158% · median signed +41% · MAE 58 g · within ±25%: 14% |

- Shipped pipeline kcal vs Nutrition5k dish kcal: MAE 160 kcal (true mean 187). Rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.
- Fallback rate: 46% of 71 detected items.

## TRAIN (reference): 270 dishes

- YOLO put ≥1 box on 267/270 photos; share of true foods boxed: 93%; every food boxed on 238 plates.
- Depth Anything plate distance ÷ true distance: median 2.32 (IQR 2.15–2.47); true plate distance median 35.8 cm.

| All plates | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 84% · mean abs 131% · median signed +76% · MAE 102 g · within ±25%: 17% |
| Depth Anything + 40 cm (shipped) | median abs 102% · mean abs 280% · median signed +102% · MAE 186 g · within ±25%: 11% |
| Depth Anything + 25 cm (tuned) | median abs 72% · mean abs 80% · median signed -52% · MAE 77 g · within ±25%: 20% |
| True depth + density calibration | median abs 24% · mean abs 50% · median signed +1% · MAE 50 g · within ±25%: 52% |
| Depth Anything + 28 cm + calibration (tuned) | median abs 68% · mean abs 69% · median signed -59% · MAE 71 g · within ±25%: 18% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 82% · mean abs 125% · median signed +72% · MAE 108 g · within ±25%: 17% |

| Only plates with every food boxed (238) | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 84% · mean abs 137% · median signed +82% · MAE 97 g · within ±25%: 17% |
| Depth Anything + 40 cm (shipped) | median abs 138% · mean abs 307% · median signed +138% · MAE 193 g · within ±25%: 11% |
| Depth Anything + 25 cm (tuned) | median abs 64% · mean abs 80% · median signed -43% · MAE 69 g · within ±25%: 21% |
| True depth + density calibration | median abs 23% · mean abs 50% · median signed +3% · MAE 47 g · within ±25%: 54% |
| Depth Anything + 28 cm + calibration (tuned) | median abs 61% · mean abs 67% · median signed -51% · MAE 63 g · within ±25%: 19% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 83% · mean abs 129% · median signed +80% · MAE 102 g · within ±25%: 16% |

- Shipped pipeline kcal vs Nutrition5k dish kcal: MAE 151 kcal (true mean 178). Rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.
- Fallback rate: 38% of 395 detected items.

## Check: does the plate ring explain the true-depth over-estimate?

Hypothesis (from code review): when a box covers the whole plate, the ring used for the plate level lands on the table, so the plate is counted as food. If true, big boxes should over-estimate more. Compare:

| Plates with every food boxed | Plates | True-depth error |
|---|---|---|
| largest box < 30% of photo | 259 | median abs 84% · mean abs 127% · median signed +83% · MAE 79 g · within ±25%: 19% |
| largest box ≥ 30% of photo | 16 | median abs 68% · mean abs 277% · median signed +68% · MAE 283 g · within ±25%: 6% |

## Detection rate per food (all 319 plates)

pizza 100% (n=104), carrot 97% (n=61), broccoli 90% (n=58), bacon 100% (n=54), white_rice 62% (n=39), chicken_breast 47% (n=32), baked_potato 93% (n=29), steak 75% (n=20), green_beans 76% (n=17), pork_chop 14% (n=7), avocado 100% (n=6), chicken_thigh 0% (n=6), yeast_bread 100% (n=2), hash_brown 100% (n=2), waffle 100% (n=1), fried_rice 100% (n=1)
