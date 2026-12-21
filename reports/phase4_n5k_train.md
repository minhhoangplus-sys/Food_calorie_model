# Phase 4 — frozen app on Nutrition5k TRAIN plates (270 scored of 270)

0 plate(s) left out: 0 g of foods in our 25 classes (no % error possible).

Truth = weighed grams of the plate's foods that map to our 25 classes; kcal truth = the dish total (includes the ≤10% unmapped ingredients). Foods the app missed count as 0 g; foods it added that are not on the plate don't count for grams but do count for kcal.

## Grams per plate

| Distance | Plates | Median error | Median signed | Within ±25% | Mean abs error | kcal MAE |
|---|---|---|---|---|---|---|
| **App as shipped** (fixed 35.8 cm stand height) | 270 | 14% | +2% | 76% | 29 g | 51 kcal |
| Best case: each plate's true distance (depth sensor) | 270 | 13% | +2% | 76% | 30 g | 52 kcal |
| Comparison: Depth Anything distance (old option) | 270 | 22% | +3% | 56% | 39 g | 69 kcal |

Only plates where the app named every true food (249): median error 14%, within ±25% 77%.

## App details

- Mean true plate: 99 g, 178 kcal. Stand height used 35.8 cm; true distances median 35.8 cm.
- True foods named by the app: 96%; every food named on 249/270 plates.
- Fallback (standard serving): 10 of 383 food items.
- 'Please check' flag on 45/270 plates: kcal MAE flagged 83 vs not flagged 45.

## Per food (app), median signed gram error

| Food | Portions | Median signed | Missed (0 g) |
|---|---|---|---|
| pizza | 92 | +1% | 1 |
| carrot | 55 | +0% | 0 |
| broccoli | 50 | -0% | 6 |
| bacon | 43 | -3% | 1 |
| white_rice | 34 | -98% | 16 |
| chicken | 28 | +6% | 2 |
| baked_potato | 27 | +1% | 2 |
| red_meat | 24 | +6% | 1 |
| green_beans | 13 | -6% | 3 |
| avocado | 6 | +19% | 0 |
| hash_brown | 2 | -22% | 0 |
| waffle | 1 | +27% | 0 |
| fried_rice | 1 | -100% | 1 |
| yeast_bread | 1 | -30% | 0 |
