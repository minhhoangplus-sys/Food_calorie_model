# Step 4: 28-Class vs. 25-Class Fair Validation Comparison Report

> **Generated (UTC):** 2026-12-05 12:13:59 UTC
> **Evaluation Policy:** Strictly on the **validation split (`val`, 536 images, 734 boxes)**. The held-out `test` split was **NOT** touched (`runs/resolved_data_28_val_only.yaml` and `runs/resolved_data_25.yaml` have no `test` key).

---

## 1. Reference Only (NOT Directly Comparable): 28-Class YOLO11n on 28 Classes

> [!WARNING]
> Merging 5 cooked-meat classes into 2 clusters (`chicken_breast` + `chicken_thigh` -> `chicken`; `meat_loaf` + `pork_chop` + `steak` -> `red_meat`) makes the classification task easier. Raw 28-class metrics and 25-class metrics are **not directly comparable**.

| Model | Dataset | Precision | Recall | mAP@50 | mAP@50-95 | GPU Mean (ms) | CPU Mean (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **yolo11n** (`models/yolo11.pt`) | 28-class (`val`) | 0.6798 | 0.5957 | 0.6491 | 0.4739 | 25.76 | 78.80 |

---

## 2. Comparable Baseline: Post-Hoc Merged 28->25 vs. Retrained 25-Class (`val`, IoU >= 0.50)

To compare fairly on the **exact same 25-class ground truth** (536 images, 734 boxes), `models/yolo11.pt` (28-class) predictions are remapped (`old_id -> new_id`) **before** greedy 1-to-1 matching at identical confidence thresholds. A merged-class NMS sensitivity check (`iou=0.70` within same remapped class) is also reported.

| Conf | Model Variant | Precision | Recall | F1 | TP | FP | FN | Wrong-Class Errors | Missed GT |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.15 | 28c YOLO11n (post-hoc merged) | 0.5364 | 0.6826 | 0.6007 | 501 | 433 | 233 | 114 | 119 |
| 0.15 | 28c YOLO11n (post-hoc + class NMS) | 0.5463 | 0.6826 | 0.6069 | 501 | 416 | 233 | 114 | 119 |
| 0.15 | **25c YOLO11n (retrained)** | 0.5812 | 0.6921 | 0.6318 | 508 | 366 | 226 | 106 | 120 |
| 0.15 | 25c YOLOv8n (retrained) | 0.5036 | 0.6744 | 0.5766 | 495 | 488 | 239 | 122 | 117 |
| 0.25 | 28c YOLO11n (post-hoc merged) | 0.6408 | 0.6417 | 0.6413 | 471 | 264 | 263 | 98 | 165 |
| 0.25 | 28c YOLO11n (post-hoc + class NMS) | 0.6443 | 0.6417 | 0.6430 | 471 | 260 | 263 | 98 | 165 |
| 0.25 | **25c YOLO11n (retrained)** | 0.6441 | 0.6485 | 0.6463 | 476 | 263 | 258 | 97 | 161 |
| 0.25 | 25c YOLOv8n (retrained) | 0.5992 | 0.6253 | 0.6120 | 459 | 307 | 275 | 113 | 162 |
| 0.40 | 28c YOLO11n (post-hoc merged) | 0.7385 | 0.5695 | 0.6431 | 418 | 148 | 316 | 74 | 242 |
| 0.40 | 28c YOLO11n (post-hoc + class NMS) | 0.7398 | 0.5695 | 0.6436 | 418 | 147 | 316 | 74 | 242 |
| 0.40 | **25c YOLO11n (retrained)** | 0.7383 | 0.5995 | 0.6617 | 440 | 156 | 294 | 68 | 226 |
| 0.40 | 25c YOLOv8n (retrained) | 0.7104 | 0.5681 | 0.6313 | 417 | 170 | 317 | 87 | 230 |
| 0.45 | 28c YOLO11n (post-hoc merged) | 0.7763 | 0.5436 | 0.6394 | 399 | 115 | 335 | 56 | 279 |
| 0.45 | 28c YOLO11n (post-hoc + class NMS) | 0.7778 | 0.5436 | 0.6399 | 399 | 114 | 335 | 56 | 279 |
| 0.45 | **25c YOLO11n (retrained)** | 0.7670 | 0.5831 | 0.6625 | 428 | 130 | 306 | 61 | 245 |
| 0.45 | 25c YOLOv8n (retrained) | 0.7486 | 0.5395 | 0.6271 | 396 | 133 | 338 | 74 | 264 |

- **Effect of merging alone (post-hoc 28->25 vs raw 28-class `yolo11n`):** at `conf=0.25`, wrong-class errors drop from **123** to **98** (-25), lifting F1 from 0.6072 to 0.6413. At `conf=0.40`, wrong-class errors drop from **92** to **74** (-18), lifting F1 from 0.6154 to 0.6431.
- **Effect of retraining on 25 classes (`25c YOLO11n` vs post-hoc merged `28c YOLO11n`):**
  - At `conf=0.25`: Precision 0.6408 -> **0.6441** (+0.0033), Recall 0.6417 -> **0.6485** (+0.0068), F1 0.6413 -> **0.6463** (+0.0050), Wrong-Class 98 -> **97**.
  - At `conf=0.40`: Precision 0.7385 -> **0.7383** (-0.0002), Recall 0.5695 -> **0.5995** (+0.0300), F1 0.6431 -> **0.6617** (+0.0186), Wrong-Class 74 -> **68**.

---

## 3. 25-Class Retrained Models (Both Architectures, Seed 42)

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Best Conf (Balanced) | Balanced Score | FP / img | GPU Mean / Med / P95 (ms) | CPU Mean (ms) | Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **yolov8n** (`yolov8n_vfn25`) | 0.6868 | 0.5786 | 0.6563 | 0.4672 | 0.40 | 0.5753 | 0.3172 | 23.28 / 16.92 / 63.16 | 69.58 | - |
| **yolo11n** (`yolo11n_vfn25`) | **0.7083** | **0.6356** | **0.7056** | **0.5069** | 0.15 | **0.6090** | 0.6828 | **19.88 / 16.87 / 38.04** | **60.10** | **YES** |

- **Selected Winner:** `yolo11n` (`mAP@50-95 = 0.5069` in `benchmark_val.py` / `0.507` rounded in Ultralytics output, `mAP@50 = 0.7056`), outperforming `yolov8n` by **+0.0397 mAP@50-95** and **+0.0493 mAP@50**, with faster GPU (`19.88 ms` vs `23.28 ms`) and CPU (`60.10 ms` vs `69.58 ms`) latency.
- **Seed 43 note:** skipped because combined seed-42 training time was 111.27 min (>= 30 min).

---

## 4. Per-Class mAP@50 (All 25 Classes) & Top Remaining Confused Pairs on `val`

| ID | Class | Val Img / Box | 25c YOLO11n mAP@50 | 25c YOLO11n mAP@50-95 | 25c YOLOv8n mAP@50 | 28c YOLO11n Ref mAP@50 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 0 | avocado | 16 / 18 | 0.9068 | 0.5988 | 0.9281 | 0.9375 |
| 1 | bacon | 13 / 21 | 0.3814 | 0.2069 | 0.2479 | 0.2725 |
| 2 | baked_beans | 16 / 19 | 0.8788 | 0.7404 | 0.8537 | 0.8345 |
| 3 | baked_potato | 30 / 32 | 0.6004 | 0.4431 | 0.5001 | 0.5547 |
| 4 | broccoli | 14 / 23 | 0.5525 | 0.3865 | 0.6359 | 0.6654 |
| 5 | cabbage | 14 / 14 | 0.6100 | 0.4499 | 0.6351 | 0.6430 |
| 6 | carrot | 17 / 21 | 0.4297 | 0.2134 | 0.3523 | 0.3517 |
| 7 | cheese_burger | 15 / 18 | 0.9695 | 0.7337 | 0.8953 | 0.9199 |
| 8 | **chicken** *(merged)* | 54 / 62 | 0.5895 | 0.4387 | 0.5262 | chicken_breast:0.3685 / chicken_thigh:0.5422 |
| 9 | chicken_tender | 24 / 33 | 0.7434 | 0.5085 | 0.7499 | 0.6434 |
| 10 | chips | 38 / 42 | 0.8926 | 0.6754 | 0.8200 | 0.8054 |
| 11 | french_fries | 17 / 25 | 0.5533 | 0.4069 | 0.4369 | 0.5040 |
| 12 | fried_egg | 20 / 32 | 0.6177 | 0.4139 | 0.6827 | 0.7960 |
| 13 | fried_rice | 41 / 42 | 0.7960 | 0.5064 | 0.6705 | 0.7230 |
| 14 | green_beans | 17 / 17 | 0.8754 | 0.5578 | 0.7941 | 0.8896 |
| 15 | hash_brown | 21 / 24 | 0.4077 | 0.2718 | 0.4720 | 0.3920 |
| 16 | mashed_potatoes | 26 / 33 | 0.7704 | 0.5785 | 0.7652 | 0.8410 |
| 17 | pancake | 15 / 15 | 0.9098 | 0.6979 | 0.8320 | 0.8305 |
| 18 | pasta | 45 / 48 | 0.7983 | 0.6497 | 0.7062 | 0.8290 |
| 19 | pizza | 19 / 27 | 0.8107 | 0.6447 | 0.7774 | 0.7520 |
| 20 | **red_meat** *(merged)* | 87 / 99 | 0.7526 | 0.5365 | 0.6900 | meat_loaf:0.4611 / pork_chop:0.4269 / steak:0.5964 |
| 21 | shrimp | 17 / 22 | 0.5585 | 0.4162 | 0.5146 | 0.4109 |
| 22 | waffle | 12 / 13 | 0.8845 | 0.6860 | 0.8496 | 0.9224 |
| 23 | white_rice | 14 / 15 | 0.7985 | 0.5217 | 0.6689 | 0.7588 |
| 24 | yeast_bread | 17 / 19 | 0.5516 | 0.3887 | 0.4029 | 0.5030 |

- **Merged cluster highlights (`yolo11n`):**
  - **`chicken`** (62 val boxes): `mAP@50 = 0.5895` vs old sub-classes `chicken_breast:0.3685 / chicken_thigh:0.5422`.
  - **`red_meat`** (99 val boxes): `mAP@50 = 0.7526` vs old sub-classes `meat_loaf:0.4611 / pork_chop:0.4269 / steak:0.5964`.
  - **`chicken_tender`** (kept separate, 33 val boxes): `mAP@50 = 0.7434` vs 28-class `0.6434`.

### Top Remaining Confused Pairs on `val` (25-Class `yolo11n`, IoU >= 0.50)

**At `conf = 0.25`** (top undirected pairs; total wrong-class = 97):

| Undirected Pair | Count |
| :--- | :---: |
| chicken <-> red_meat | 14 |
| chicken <-> chicken_tender | 4 |
| chicken_tender <-> red_meat | 4 |
| bacon <-> shrimp | 4 |
| bacon <-> red_meat | 3 |
| cabbage <-> mashed_potatoes | 3 |
| green_beans <-> pasta | 2 |
| fried_rice <-> hash_brown | 2 |
| fried_rice <-> white_rice | 2 |
| fried_rice <-> pasta | 2 |

**Directed breakdown (`GT -> Predicted`) at `conf = 0.25` and `conf = 0.40`:**

| Conf | GT Class | Predicted Class | Count |
| :---: | :--- | :--- | :---: |
| 0.25 | red_meat | chicken | 8 |
| 0.25 | chicken | red_meat | 6 |
| 0.25 | shrimp | bacon | 4 |
| 0.25 | chicken | chicken_tender | 3 |
| 0.25 | bacon | red_meat | 3 |
| 0.25 | chicken_tender | red_meat | 3 |
| 0.25 | fried_rice | hash_brown | 2 |
| 0.25 | fried_rice | white_rice | 2 |
| 0.40 | red_meat | chicken | 8 |
| 0.40 | chicken_tender | red_meat | 3 |
| 0.40 | chicken | chicken_tender | 2 |
| 0.40 | fried_rice | hash_brown | 2 |
| 0.40 | chicken | red_meat | 2 |
| 0.40 | shrimp | bacon | 2 |
| 0.40 | shrimp | baked_potato | 2 |
| 0.40 | chips | hash_brown | 2 |

For comparison, the 28-class `yolo11n` baseline at `conf=0.25` had top undirected pairs: pork_chop <-> steak (8), chicken_breast <-> pork_chop (7), chicken_thigh <-> pork_chop (7), meat_loaf <-> steak (6), chicken_breast <-> chicken_thigh (5).

---

## 5. Single-Source-of-Truth Synchronization Confirmation

All 6 primary 25-class artifacts (plus `nutrition_variants.csv`) were verified to share the exact same 25 class names and order (`0..24`):
`avocado, bacon, baked_beans, baked_potato, broccoli, cabbage, carrot, cheese_burger, chicken, chicken_tender, chips, french_fries, fried_egg, fried_rice, green_beans, hash_brown, mashed_potatoes, pancake, pasta, pizza, red_meat, shrimp, waffle, white_rice, yeast_bread`.

| Artifact | SHA256 | Size (bytes) | Verified Content |
| :--- | :--- | :---: | :--- |
| `models/best.pt` | `43973FFFC355FB4482CAE008581E9BE6D5B1F6AF8F126BDF8773807154EFDA01` | 5505491 | 25/25 `model.names` == 0..24 |
| `models/model_meta.json` | `AAB5133961D22A0C29703ABF50FC8BC4BFD86C1C3571DB8B111E2FD1E9036047` | 1187 | `nc=25`, `v2_25class`, relative paths |
| `yolo_dataset_25/data.yaml` | `858125A4FD406E41746B1E26FA924E477CBA35F2FBEF4DC44EF6D0B91D20FF1F` | 483 | `nc=25`, 0..24, no `path` key |
| `data_pipeline/class_mapping_25.csv` | `2320F1B680A4D991BE9D17D33FD7B37062C8E43EE7EA22563D5430A281E7970E` | 986 | 25 rows, `new_id` 0..24 |
| `usda_data/nutrition_density_table.json` | `E70B066021B5C175681991CDC615BDDEE1933742160948EEA500A6D8FEC99D09` | 31179 | 25 classes + 5 variants |
| `usda_data/nutrition_table.csv` | `CD62253DF4481B55B7AB554507A294318159D989F8094D42518D45936639EC6B` | 8556 | 25 rows (`chicken`, `red_meat` derived) |
| `usda_data/nutrition_variants.csv` | `A81C8DA0D31E011B473181FAF578BE9AF8A782B9E895894B2BB3E0CB05AEBEA7` | 2055 | 5 variant rows |

---

## 6. Caveat: Validation Optimism & Held-Out Test Isolation

The two meat-cluster merges (`chicken_breast` + `chicken_thigh` -> `chicken`; `pork_chop` + `steak` + `meat_loaf` -> `red_meat`) were selected **after inspecting confusion errors on the `val` split**, and confidence thresholds were swept on `val`. Consequently, the observed `val` improvements are **optimistically biased** for those merged classes and threshold choices. Final, unbiased generalization metrics will be measured once on the untouched held-out `test` split (1,016 images / 1,368 boxes) in **Step 6**.
