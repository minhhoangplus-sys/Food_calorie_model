# YOLO improvement experiments (2026-12-04 → 2026-12-09): what we tried and why we kept YOLO11n

All experiments: 28 classes, scored on **VFN val only (547 images, 749 boxes)**; VFN test untouched.
The per-experiment reports, scripts, FoodSeg103 data and the yolo11s checkpoint were deleted on 2026-12-11
to keep the repo small; this page is the record. Baseline = Step 4 winner `models/best.pt` (`reports/val_benchmark_report.md`).

## Results

| Experiment | What changed | P | R | mAP50 | mAP50-95 | CPU / image |
|---|---|---|---|---|---|---|
| **Baseline: YOLO11n** (Step 4) | VFN train 3,576 images, 640 px, 80 epochs | 0.686 | 0.589 | 0.653 | **0.475** | **~25 ms** |
| Exp 0: agnostic NMS | same model, overlapping boxes of different classes → keep one | 0.623 | 0.590 | 0.597 | — | same |
| Exp 1a: YOLO11s | bigger model, same data | 0.665 | 0.619 | 0.661 | 0.477 | ~57 ms |
| Exp 1b: YOLO11s + FoodSeg103 | + 887 FoodSeg103 images (classes that map 1-to-1) + 350 VFN hard negatives = 4,813 images | 0.705 | 0.579 | 0.655 | 0.473 | ~57 ms |
| Exp 2: YOLO11s, 768 px | fine-tune Exp 1a 30 epochs at 768 px + 225 extra broccoli/carrot/shrimp + 100 negatives, rotation/mixup | — | — | 0.645 | 0.452 | slower |

Exp 0 row: P/R/mAP50 at conf 0.25 (Exp 0 baseline at the same setting: P 0.602, R 0.617, mAP50 0.653).
Exp 1a with FP16 (`half=True`) gave the same accuracy (0.4770) on GPU (~11–12 ms).

## What we learned

| Question | Answer |
|---|---|
| Does a bigger model help? | Barely: YOLO11s +0.002 mAP50-95 but **~2.3× slower on CPU** (57 vs 25 ms). Not worth it for a web/phone app. |
| Does more data (FoodSeg103) help? | Mixed: precision up, shrimp +20%, carrot +11%, but baked_potato −18%, pizza −11%, pork_chop −10% (different photo style, class imbalance). Overall no gain. |
| Does a larger image size help? | No: Exp 2 scored lower (0.452). |
| What are the real errors? | Error audit on `best.pt`: 18% of boxes in the right place with the **wrong meat name** (chicken_breast / chicken_thigh / pork_chop / steak / meat_loaf look alike), multi-food photos found 47–48% vs single-food 73%, small foods (<5% of the photo) 15–19%. |
| What fixed the meat confusion? | Not a bigger model: the teammate **merged the look-alike meats** into `chicken` and `red_meat` (25 classes). The 25-class YOLO11n scored **0.507** mAP50-95 on VFN val (536 images, 11 test duplicates removed). This became the Phase 1 model. |
| agnostic NMS? | On VFN val it removed all 60 overlapping pairs but lost recall when the wrong meat scored higher. Re-tested later on calories (Phase 1, 25 classes, N5k train plates): kcal MAE 109.6 → 104.9, no real food lost (`agnostic_nms_train_ab.md`). |

## Decision

Keep **YOLO11n** (small, ~25 ms CPU) and improve the **labels and classes** instead of the model size:
25-class merge → overhead fine-tune on Nutrition5k → hand-fixed Nutrition5k train labels (`n5k_clean_labels_compare.md`).

Reference: the VFN paper (arXiv 2012.03368, Faster R-CNN + DenseNet-121, all 82 VFN classes) reports mAP50 0.401.
