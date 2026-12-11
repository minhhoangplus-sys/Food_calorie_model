# VFN val, 536 images / 734 boxes (11 val images that duplicate test images are dropped)

| Model | Classes | Boxes scored | mAP50-95 | mAP50 | Precision | Recall |
|---|---|---|---|---|---|---|
| best.pt | 28 | 734 | 0.4729 | 0.6495 | 0.6821 | 0.5909 |
| best_n5k.pt | 28 | 734 | 0.4693 | 0.6452 | 0.6973 | 0.5684 |
| best_v1_25class.pt | 25 | 734 | 0.5036 | 0.7032 | 0.7097 | 0.6292 |
| best_n5k_25.pt | 25 | 734 | 0.5068 | 0.7014 | 0.7380 | 0.6230 |

28-class and 25-class mAP are not apples-to-apples: the 25-class model merges look-alike meats, which are the hardest classes.
