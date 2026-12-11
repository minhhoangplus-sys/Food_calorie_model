# Detection: before vs after Nutrition5k fine-tuning

Nutrition5k test boxes: team-reviewed labels.

| Model | Data | mAP50-95 | mAP50 | Precision | Recall |
|---|---|---|---|---|---|
| best_v1_25class.pt | VFN val | 0.5036 | 0.7032 | 0.7097 | 0.6292 |
| best_v1_25class.pt | Nutrition5k test | 0.3573 | 0.6173 | 0.5325 | 0.6160 |
| best_n5k_25.pt | VFN val | 0.5068 | 0.7014 | 0.7380 | 0.6230 |
| best_n5k_25.pt | Nutrition5k test | 0.7217 | 0.8276 | 0.8269 | 0.8008 |
