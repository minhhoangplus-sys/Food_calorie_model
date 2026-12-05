# Validation Benchmark Report (25 classes)

> **Generated (UTC):** 2026-12-05 11:49:26 UTC
> **Evaluation Policy:** Evaluated strictly on the **validation split (`val`)**. The held-out `test` split was **NOT** touched in this step.

## 1. Validation Split Composition
- **Total images:** 536
- **Single-item (`1 box`):** 420
- **Multi-class (`>=2 distinct classes`):** 65
- **Same-class multi-instance (`>=2 boxes, 1 class`):** 51

## 2. Model Comparison (Validation Set)

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Best Conf | Balanced F1 | FP / img |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **yolov8n** | 0.6868 | 0.5786 | 0.6563 | **0.4672** | 0.40 | 0.5753 | 0.3172 |
| **yolo11n** | 0.7083 | 0.6356 | 0.7056 | **0.5069** | 0.15 | 0.6090 | 0.6828 |

## 3. Single-Image (`batch=1`) Inference Latency (Target `< 100 ms`)

| Model | Primary Device | Mean (ms) | Median (ms) | P95 (ms) | CPU Mean (ms) | Meets Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **yolov8n** | 0 | 23.28 | 16.92 | 63.16 | 69.58 | PASS |
| **yolo11n** | 0 | 19.88 | 16.87 | 38.04 | 60.10 | PASS |

## 4. Selected Winner
- **Winning Model:** `yolo11n` (`mAP@50-95 = 0.5069`, `mAP@50 = 0.7056`)
- **Recommended Confidence Threshold:** `0.15`
- **Exported Checkpoint:** `models/best.pt`
- **Metadata:** `models/model_meta.json`

## 5. Confidence Threshold Sweep — `yolo11n` (`val` set, IoU >= 0.50)

| Conf | Precision | Recall | F1 | Multi-Item Recall | Multi-Item F1 | FP / img | FN / img |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.15 | 0.5812 | 0.6921 | 0.6318 | 0.5637 | 0.5861 | 0.6828 | 0.4216 |
| 0.20 | 0.6146 | 0.6649 | 0.6387 | 0.5159 | 0.5694 | 0.5709 | 0.4590 |
| 0.25 | 0.6441 | 0.6485 | 0.6463 | 0.5000 | 0.5688 | 0.4907 | 0.4813 |
| 0.30 | 0.6784 | 0.6294 | 0.6530 | 0.4745 | 0.5612 | 0.4086 | 0.5075 |
| 0.35 | 0.7027 | 0.6117 | 0.6540 | 0.4554 | 0.5553 | 0.3545 | 0.5317 |
| 0.40 | 0.7383 | 0.5995 | 0.6617 | 0.4395 | 0.5476 | 0.2910 | 0.5485 |
| 0.45 | 0.7670 | 0.5831 | 0.6625 | 0.4299 | 0.5499 | 0.2425 | 0.5709 |
| 0.50 | 0.7874 | 0.5599 | 0.6545 | 0.3981 | 0.5274 | 0.2071 | 0.6026 |
| 0.55 | 0.7947 | 0.5327 | 0.6378 | 0.3662 | 0.4989 | 0.1884 | 0.6399 |
| 0.60 | 0.8266 | 0.5000 | 0.6231 | 0.3185 | 0.4556 | 0.1437 | 0.6847 |
