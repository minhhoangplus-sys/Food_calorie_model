# Evaluation results: food calorie module (handover version, 2026-12-21)

One-page summary of the final scores of the module handed to ICT. Every number below comes from a report in this
folder; the source is named in each section. Numbers carry their sample size and what they do not cover.

**What was evaluated:** the app as shipped (`pipeline/pipeline_config.yaml`, frozen at commit `7b5619f`):
YOLO11n, 25 classes (`models/best_n5k_25_clean.pt`), confidence ≥ 0.15, class-agnostic NMS (IoU 0.7) → MobileSAM
masks → grams = mask area × grams-per-cm² (fitted on Nutrition5k TRAIN plates) with a fixed camera distance and the
lens read from the photo → kcal from the USDA-based nutrition table → "please check" flags.

**Data rules kept:** everything was tuned on VFN train/val and Nutrition5k (N5k) train only. The two test sets were
each scored **once**, after the app was frozen, by scripts that refuse a second run:
VFN test (Step 6) and the 49 N5k test plates (Phase 4).

## 1. Model choice (Step 4, VFN val, 28 classes; `val_benchmark_report.md`)

| Model | Precision | Recall | mAP50 | mAP50-95 | GPU latency (median) |
|---|---|---|---|---|---|
| YOLOv8n | 0.688 | 0.546 | 0.628 | 0.447 | 8.0 ms |
| **YOLO11n (chosen)** | 0.686 | 0.589 | 0.653 | **0.475** | 8.6 ms |

The team later merged five look-alike meats into `chicken` and `red_meat` (25 classes) and fine-tuned on overhead
N5k train photos with cleaned labels. Final model on VFN val (536 photos): mAP50-95 **0.501**, mAP50 0.693
(`n5k_clean_labels_compare.md`).

## 2. Finding and naming foods: VFN test, once (Step 6; `step6_final_vfn.md`)

1,016 photos, 1,368 true boxes, never used before.

| Photos | Count | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **All** | 1016 | 0.762 | 0.562 | 0.647 | **0.455** |
| One food | 807 | 0.774 | 0.700 | 0.762 | 0.564 |
| 2+ different foods | 133 | 0.577 | 0.420 | 0.466 | 0.295 |
| 2+ pieces of one food | 76 | 0.557 | 0.456 | 0.536 | 0.365 |

- Per food (mAP50-95): hardest shrimp 0.19, bacon 0.23, carrot / hash brown / white rice 0.33; best pizza 0.66,
  cheese burger 0.62, fried rice 0.61.
- Confusion matrix: `step6/vfn_test_confusion_matrix_normalized.png`. Most common mix-up: chicken ↔ red meat (22 + 13 boxes).
- At app settings: 887 right, 236 wrong name, 245 missed, 388 extra. The user has to make **0.86 corrections per photo**
  (54% of photos need none; 2.2 on photos with 2+ different foods).
- Small foods (< 5% of the photo): 17% found (52 boxes) vs 67% for larger foods.
- kcal error caused by detection alone (every box gets its standard serving): 114 kcal per photo (true mean 295).

## 3. Grams and kcal against weighed food: 49 N5k test plates, once (Phase 4; `phase4_final_n5k.md`)

| | Median gram error | Within ±25% | kcal mean abs error |
|---|---|---|---|
| **Final app** (lab lens, fixed 35.8 cm stand height) | **19%** | **61%** | **62 kcal** (true mean 187) |
| Best case: each plate's true distance | 18% | 69% | 56 kcal |
| Earlier app (Phase 1: Depth Anything distance) | 31% | 41% | 114 kcal |

- Foods named: 91%; all foods on 42/49 plates. Fallback to a standard serving: 1 of 70 items.
- "Please check" flag on 8/49 plates; their kcal error averages 179 kcal vs 40 kcal on the other 41.
- Weakest food: white rice, 3 of 5 portions missed.
- Mass-estimation error (MAE) on the 49 test plates: 62 kcal/plate. For scale only (not the same task): the
  Nutrition5k authors' photo-only model has about 26% calorie error.

## 4. Real phone photos (Phase 3; `phase3_real_photos.md`, lens fix in §4b)

33 photos of 7 weighed portions, one phone (Xiaomi Redmi 14C), one plate, held at about 30 cm (a bank card in each
photo gives the true height, median 30.3 cm). The app with its fixed 30 cm: median gram error **36%**, mostly too low
(signed −26%), 27% of photos within ±25%. With each photo's true height: 34%. Very small sample: one person, one phone.

## 5. Speed (Step 7; `step7_latency_gpu.json`, `step7_latency_cpu.json`)

Per photo, after the models are loaded (loading takes ~3 s once). App settings, no Depth Anything.

| Photos | Device | YOLO | MobileSAM | grams + kcal | **Total (median)** |
|---|---|---|---|---|---|
| 20 N5k train photos, 640×480 | GPU (RTX 4060 Laptop) | 6 ms | 45 ms | 7 ms | **66 ms** (p95 71) |
| same | CPU (Ryzen 7 8745H, 8 threads) | 19 ms | 658 ms | 7 ms | **0.70 s** (p95 0.84) |
| 8 phone photos, 3072×4080 | GPU | 7 ms | 66 ms | 5 ms | **0.14 s** |
| same | CPU | 24 ms | 873 ms | 5 ms | **0.96 s** |

MobileSAM is most of the time on CPU. One laptop only; a cloud server CPU may be slower or faster.

## 6. What these results do not cover

- **Detection** is scored on one dataset (VFN: mostly American dishes) with 25 classes; Vietnamese dishes are not covered.
- **Grams** are scored on lab photos (fixed stand, simple plates, 10 of 25 foods). 16 foods have no weighed data:
  their grams-per-cm² is a guess (density × 1.27 cm), and the app flags them.
- **Phone use** is checked on 33 photos from one phone. How steadily real users hold the phone at 30 cm is not measured;
  ±5 cm changes grams by about ±30%.
- Each test set was scored once: no error bars.
- Depth Anything V2 (an AI distance estimator) was tested and dropped: on phone photos its distance was 2.3–5.5× wrong
  (Phase 3). It stays available as a config option only.
