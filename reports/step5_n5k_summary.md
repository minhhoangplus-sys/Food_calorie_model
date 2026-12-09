# Step 5 on Nutrition5k — results

Dishes: 319 (train 270, test 49). Truth = weighed grams of the plate's foods that map to our 28 classes.
Foods YOLO missed count as 0 g. Test numbers are scored once, after tuning on train.

## Tuned on train (plates where YOLO boxed every true food)
- Train plates used: 92. Best plate distance for Depth Anything: **25 cm** (shipped 40 cm).
- True-depth grams ÷ weighed grams (median): 1.48. If all of that were focal length, FoV would be 59.4° (spec 69.4°); it also contains plate-level and density error, so treat it as an upper bound, not a measured FoV.

## TEST: 49 dishes

- YOLO put ≥1 box on 37/49 photos; share of true foods boxed: 36%; every food boxed on 15 plates.
- Depth Anything plate distance ÷ true distance: median 2.36 (IQR 2.05–2.48); true plate distance median 35.7 cm.

| All plates | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 100% · mean abs 109% · median signed -100% · MAE 98 g · within ±25%: 12% |
| Depth Anything + 40 cm (shipped) | median abs 100% · mean abs 153% · median signed -100% · MAE 120 g · within ±25%: 2% |
| Depth Anything + 25 cm (tuned) | median abs 100% · mean abs 88% · median signed -100% · MAE 78 g · within ±25%: 10% |
| True depth + density calibration | median abs 100% · mean abs 94% · median signed -100% · MAE 82 g · within ±25%: 12% |
| Depth Anything + 24 cm + calibration (tuned) | median abs 100% · mean abs 89% · median signed -100% · MAE 83 g · within ±25%: 2% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 100% · mean abs 124% · median signed -100% · MAE 91 g · within ±25%: 6% |

| Only plates with every food boxed (15) | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 48% · mean abs 126% · median signed +27% · MAE 47 g · within ±25%: 33% |
| Depth Anything + 40 cm (shipped) | median abs 100% · mean abs 262% · median signed +66% · MAE 102 g · within ±25%: 7% |
| Depth Anything + 25 cm (tuned) | median abs 73% · mean abs 76% · median signed -60% · MAE 40 g · within ±25%: 20% |
| True depth + density calibration | median abs 31% · mean abs 92% · median signed +7% · MAE 39 g · within ±25%: 33% |
| Depth Anything + 24 cm + calibration (tuned) | median abs 70% · mean abs 72% · median signed -66% · MAE 40 g · within ±25%: 7% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 117% · mean abs 195% · median signed +117% · MAE 69 g · within ±25%: 20% |

- Shipped pipeline kcal vs Nutrition5k dish kcal: MAE 151 kcal (true mean 187). Rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.
- Fallback rate: 39% of 41 detected items.

## TRAIN (reference): 270 dishes

- YOLO put ≥1 box on 195/270 photos; share of true foods boxed: 38%; every food boxed on 92 plates.
- Depth Anything plate distance ÷ true distance: median 2.34 (IQR 2.16–2.50); true plate distance median 35.7 cm.

| All plates | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 100% · mean abs 159% · median signed -100% · MAE 117 g · within ±25%: 11% |
| Depth Anything + 40 cm (shipped) | median abs 100% · mean abs 237% · median signed -100% · MAE 166 g · within ±25%: 4% |
| Depth Anything + 25 cm (tuned) | median abs 100% · mean abs 104% · median signed -100% · MAE 94 g · within ±25%: 9% |
| True depth + density calibration | median abs 100% · mean abs 150% · median signed -100% · MAE 111 g · within ±25%: 16% |
| Depth Anything + 24 cm + calibration (tuned) | median abs 100% · mean abs 102% · median signed -100% · MAE 94 g · within ±25%: 4% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 100% · mean abs 116% · median signed -100% · MAE 97 g · within ±25%: 10% |

| Only plates with every food boxed (92) | Error vs weighed |
|---|---|
| True depth (sensor) | median abs 57% · mean abs 284% · median signed +48% · MAE 182 g · within ±25%: 24% |
| Depth Anything + 40 cm (shipped) | median abs 209% · mean abs 511% · median signed +209% · MAE 323 g · within ±25%: 5% |
| Depth Anything + 25 cm (tuned) | median abs 66% · mean abs 117% · median signed -25% · MAE 102 g · within ±25%: 25% |
| True depth + density calibration | median abs 33% · mean abs 257% · median signed +2% · MAE 161 g · within ±25%: 45% |
| Depth Anything + 24 cm + calibration (tuned) | median abs 67% · mean abs 109% · median signed -55% · MAE 99 g · within ±25%: 13% |
| Shipped pipeline (40 cm, calibration, fallback) | median abs 83% · mean abs 161% · median signed +82% · MAE 125 g · within ±25%: 20% |

- Shipped pipeline kcal vs Nutrition5k dish kcal: MAE 183 kcal (true mean 178). Rough: dish kcal includes the ≤10% unmapped ingredients and our kcal includes wrongly detected foods.
- Fallback rate: 35% of 234 detected items.

## Check: does the plate ring explain the true-depth over-estimate?

Hypothesis (from code review): when a box covers the whole plate, the ring used for the plate level lands on the table, so the plate is counted as food. If true, big boxes should over-estimate more. Compare:

| Plates with every food boxed | Plates | True-depth error |
|---|---|---|
| largest box < 30% of photo | 98 | median abs 57% · mean abs 268% · median signed +48% · MAE 162 g · within ±25%: 26% |
| largest box ≥ 30% of photo | 9 | median abs 48% · mean abs 188% · median signed -1% · MAE 183 g · within ±25%: 22% |

## Detection rate per food (all 319 plates)

pizza 2% (n=104), carrot 89% (n=61), broccoli 79% (n=58), bacon 7% (n=54), white_rice 36% (n=39), chicken_breast 12% (n=32), baked_potato 7% (n=29), steak 20% (n=20), green_beans 71% (n=17), pork_chop 0% (n=7), avocado 50% (n=6), chicken_thigh 0% (n=6), yeast_bread 50% (n=2), hash_brown 50% (n=2), waffle 100% (n=1), fried_rice 100% (n=1)
