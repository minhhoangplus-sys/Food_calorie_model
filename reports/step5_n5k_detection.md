# Detection: before vs after Nutrition5k fine-tuning

Nutrition5k test boxes: team-reviewed labels.

| Model | Data | mAP50-95 | mAP50 | Precision | Recall |
|---|---|---|---|---|---|
| best.pt | VFN val | 0.4753 | 0.6532 | 0.6861 | 0.5887 |
| best.pt | Nutrition5k test | 0.3509 | 0.5611 | 0.4525 | 0.5329 |
| best_n5k.pt | VFN val | 0.4720 | 0.6491 | 0.7059 | 0.5684 |
| best_n5k.pt | Nutrition5k test | 0.5909 | 0.7261 | 0.8612 | 0.6407 |
