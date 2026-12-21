# Phase 4 — frozen app on Nutrition5k TEST plates (49 scored of 49)

0 plate(s) left out: 0 g of foods in our 25 classes (no % error possible).

Truth = weighed grams of the plate's foods that map to our 25 classes; kcal truth = the dish total (includes the ≤10% unmapped ingredients). Foods the app missed count as 0 g; foods it added that are not on the plate don't count for grams but do count for kcal.

## Grams per plate

| Distance | Plates | Median error | Median signed | Within ±25% | Mean abs error | kcal MAE |
|---|---|---|---|---|---|---|
| **App as shipped** (fixed 35.8 cm stand height) | 49 | 19% | -3% | 61% | 27 g | 62 kcal |
| Best case: each plate's true distance (depth sensor) | 49 | 18% | -5% | 69% | 24 g | 56 kcal |
| Comparison: Depth Anything distance (old option) | 49 | 23% | +1% | 51% | 37 g | 87 kcal |

Only plates where the app named every true food (42): median error 18%, within ±25% 64%.

## App details

- Mean true plate: 94 g, 187 kcal. Stand height used 35.8 cm; true distances median 35.7 cm.
- True foods named by the app: 91%; every food named on 42/49 plates.
- Fallback (standard serving): 1 of 70 food items.
- 'Please check' flag on 8/49 plates: kcal MAE flagged 179 vs not flagged 40.

## Per food (app), median signed gram error

| Food | Portions | Median signed | Missed (0 g) |
|---|---|---|---|
| pizza | 12 | -9% | 0 |
| bacon | 11 | -13% | 1 |
| chicken | 10 | +10% | 2 |
| broccoli | 8 | +25% | 0 |
| carrot | 6 | -18% | 1 |
| white_rice | 5 | -100% | 3 |
| green_beans | 4 | -17% | 1 |
| red_meat | 3 | +51% | 1 |
| baked_potato | 2 | -3% | 0 |
| yeast_bread | 1 | +30% | 0 |
