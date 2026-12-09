# Step 5 evaluation on Nutrition5k: design (short)

**Intent.** Get real numbers on whether the Step 5 pipeline (YOLO11n → MobileSAM → Depth Anything V2 Metric → plate anchor → grams → kcal) estimates food mass correctly. VFN has no gram labels; Nutrition5k has weighed grams, real depth and a fixed camera. The team wants results to judge, not more discussion.

**Goals**
- Depth check: Depth Anything distance vs the RealSense `depth_raw.png`.
- Formula check: grams from TRUE depth vs weighed grams (isolates mask + formula + density).
- Full pipeline: grams/kcal from Depth Anything + anchor vs weighed; YOLO detection rate on overhead photos; fallback rate.
- Tune only `assumed_plate_cm` (30–45) on the Nutrition5k train split; score the test split once.

**Non-goals.** Retraining YOLO, pseudo-labelling, EXIF focal reading, the phone pilot, changing the app's default config.

**Anti-goals.** Tuning and reporting on the same plates; touching Steps 1–4 or the VFN test set; using Nutrition5k camera settings as app defaults.

**Constraints.** Uses the 318 overhead dishes whose mass is ≥90% in our 28 classes (≈190 MB, saved to `data/nutrition5k/`, git-ignored). Python env `/home/tuan/code/myenv`. Existing pipeline code is reused, not rewritten.

**Approaches considered**
1. *Chosen:* evaluate the current pipeline on Nutrition5k as-is, tune one number. Cheapest, real answers, decides whether option 2 is needed.
2. Pseudo-label Nutrition5k with YOLO, review, fine-tune on it. Bigger; only worth it if (1) shows YOLO misses most foods on overhead photos.
3. Retrain YOLO on ~37 VFN classes first. Redoes Steps 3–4 before knowing if it helps.

**Decided.** Official Nutrition5k depth split; camera f from RealSense spec (~69° horizontal FoV), cross-checked by fitting on train; outputs CSVs in `reports/` plus a one-page summary.

**Left to the builder (my calls).** Ingredient→class mapping as already used in the overlap check ("chicken"→chicken_breast, "beef"→steak, "pork"→pork_chop, "roasted potatoes"/"potatoes"→baked_potato); true-depth formula check uses the plate as the reference level the same way the pipeline does; per-class comparison is by summed grams per class per dish.
