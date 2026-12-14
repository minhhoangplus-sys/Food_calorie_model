# Food calorie model (Data Science part)

**Photo of a meal → which foods → grams of each → kcal.** USTH group project; the DS team builds this Python module,
the ICT team builds the web app around it (FastAPI + React).

```
photo ─► ① YOLO11n: find foods (25 classes) ─► ② MobileSAM: exact outline of each food
      ─► ③ area (cm²) × grams-per-cm² = grams  ─► ④ grams × kcal/100 g = kcal
```

Step ③ needs the size of one pixel in cm: Depth Anything V2 guesses how far the camera is from the plate
(÷ 2.31, its usual over-estimate on close-up food), and `cm per pixel = distance / focal length`.

## Where we are (2026-12-11)

| Part | Status |
|---|---|
| Step 1–2: VFN data audit, YOLO dataset (28 classes, later merged to 25) | ✅ |
| Step 3: nutrition + density table (USDA kcal) | ✅ `data/nutrition_density_table.json` (28c), `models/v1_25class/` (25c) |
| Step 4: YOLOv8n vs YOLO11n on VFN val | ✅ YOLO11n (`reports/val_benchmark_report.md`) |
| Step 5: calorie engine (area method, checked on Nutrition5k weighed plates) | ✅ |
| Phase 1: 25-class model + overhead fine-tune + clean Nutrition5k labels | ✅ (`reports/phase1_25class_report.md`) |
| Phase 2: fix outliers (gentler fallback, "needs review" flag) | ⏳ next |
| Phase 3: phone-photo test with ICT (10–20 weighed meals) | ⏳ guide ready: `docs/guides/phase3_ict_photo_guide_vi.html` |
| Phase 4 / Step 6: one-time final score on VFN test | ⏳ (VFN test still untouched) |
| Phase 5 / Step 7: handover to ICT (`predict_meal()`, `test_handover.py`) | ⏳ |

## Current results

| | Score | Data |
|---|---|---|
| Food detection, mAP50-95 | **0.793** (Nutrition5k test) · **0.501** (VFN val) | 49 overhead plates · 536 VFN photos |
| Grams, median error per plate | **31%** (20% if the true camera distance were known) | 49 Nutrition5k test plates, weighed grams |
| kcal, mean absolute error | **114 kcal** (true mean 187 kcal per plate) | same |
| Speed per photo | ~1.1 s CPU (MobileSAM 0.7 s) · ~0.1 s GPU | `reports/phase1_latency_*.json` |

Model: `best_n5k_25_clean.pt` (25-class YOLO11n fine-tuned on VFN + Nutrition5k train with hand-fixed labels).
Details: `reports/n5k_clean_labels_compare.md`. Context: the Nutrition5k paper's RGB-only model is ~26% kcal error.

## Folder map

| Path | What |
|---|---|
| `Data_Preprocessing/` | Step 1–2 notebook: VFN audit, duplicate check, YOLO conversion |
| `EDA/` | 5-direction VFN Exploratory Data Analysis (`vfn_eda.ipynb`, `data/`, `figures/`, `scripts/`, 25-class merge summary) |
| `Modeling/` | Step 4: `train_yolo.py`, `benchmark_val.py`, `config.yaml` (training settings) |
| `pipeline/predict.py` | **The app**: `predict_meal(image_path)` → JSON |
| `pipeline/segmenter.py`, `depth_estimator.py`, `area_mass.py`, `nutrition.py` | ② outline, ③ distance and grams, ④ kcal |
| `pipeline/volume_estimator.py` | old 3D volume method (kept as an option, `--method volume`) |
| `pipeline/pipeline_config.yaml` | app settings: model, thresholds, camera, method (`pipeline_config_28.yaml` = old 28 classes) |
| `pipeline/eval_*.py`, `fit_area.py`, `calibrate_density.py`, `finetune_n5k.py` | tools that measure and tune the app on Nutrition5k |
| `pipeline/remap_25.py`, `build_dataset_25.py` | 28 → 25 classes (chicken_breast+thigh → chicken; steak+pork_chop+meat_loaf → red_meat) |
| `pipeline/n5k_*.py` | Nutrition5k: download, auto-boxes, review |
| `pipeline/tests/` | unit tests |
| `data/` | nutrition tables, learned grams-per-cm² (`area_calibration*.json`), `nutrition5k/` labels + README |
| `models/` | small metadata only; model weights (`*.pt`) are **not in git** (see Setup) |
| `reports/` | current results (13 files) |
| `notebooks/` | ready-to-run Google Colab demo notebook (`colab_yolo_calorie_demo.ipynb`) |
| `docs/guides/` | visual guides for teammates (open the `.html` files in a browser, incl. `lo_trinh_sau_yolo_giai_thich.html`) |

## Setup

```bash
pip install -r requirements-ds.txt
python -m unittest discover -s pipeline/tests      # run from Food_calorie_model/
```

Not in git (too big), put them next to the repo / in `models/`:

| File | Where from |
|---|---|
| `../yolo_dataset/` (VFN, YOLO format) | built from the raw VFN download by the `Data_Preprocessing` notebook; `../yolo_dataset_25/` by `pipeline/build_dataset_25.py` |
| `models/best_v1_25class.pt` | GitHub Release `v1.0` of this repo |
| `models/best_n5k_25_clean.pt` | GitHub Release `v1.1` of this repo |
| `models/mobile_sam.pt` | Ultralytics assets (MobileSAM) |
| Depth Anything V2 | downloaded automatically from Hugging Face on first run |
| Nutrition5k photos | `python pipeline/n5k_download.py` then `n5k_build_images.py` (see `data/nutrition5k/README.md`) |

## Run

```bash
python pipeline/predict.py --image path/to/photo.jpg                 # photo -> JSON (foods, grams, kcal)
python pipeline/predict.py --image x.jpg --config pipeline/pipeline_config_25_clean.yaml   # best model so far
```

Re-measure on Nutrition5k (fit on train plates only, then score):

```bash
C=pipeline/pipeline_config_25_clean.yaml
python pipeline/eval_nutrition5k.py --config $C --tag _area25clean_pre --no-summary
python pipeline/fit_area.py --csv reports/step5_n5k_dishes_area25clean_pre.csv --config $C
python pipeline/eval_nutrition5k.py --config $C --tag _area25clean
```

## Rules we follow

- **No leakage:** train/fit only on train data (VFN train/val, Nutrition5k train). Nutrition5k test (49 plates) is scored, never tuned on.
  VFN test is scored **once**, at the very end.
- Keep the tests green; add a test before new logic.
- Report every number with its data and sample size.

## Learning path (read in this order)

1. `docs/guides/project_explorer.html`: map of the whole project (made before the 25-class switch and the area method; the flow is still right).
2. `docs/guides/step4_race_report.html`, `step4_code_atlas.html`, `step4_code_guide.html`, `step4_function_guide.html`: how YOLO was trained and chosen.
3. `data/nutrition5k/README.md`: why Nutrition5k (weighed grams) and how its labels were made and fixed.
4. `reports/yolo_experiments_summary.md`: bigger models / extra data we tried, and why we kept YOLO11n.
5. `reports/phase1_25class_report.md` → `reports/n5k_clean_labels_compare.md`: the current model and its numbers.
6. `pipeline/predict.py`: read `MealPredictor.predict()` top to bottom; it follows ① → ④.

## Likely questions (short answers)

| Question | Answer |
|---|---|
| Why area, not 3D volume? | Volume needs accurate heights; Depth Anything's food heights were ~0.6× true, and even the real depth sensor gave ~33% volume error on thin foods. Area method: 31% vs volume ~90% median gram error on the same test plates. |
| Why YOLO11n, not a bigger model? | YOLO11s gained +0.002 mAP but is ~2.3× slower on CPU (`reports/yolo_experiments_summary.md`). |
| Why 25 classes, not 28? | 18% of errors were look-alike meats with the wrong name; merging them into chicken / red_meat raised VFN val mAP50-95 0.473 → 0.504 (same 536 images). Variants (e.g. steak vs pork chop) are kept for the user to pick. |
| Why Nutrition5k? | VFN has no grams. Nutrition5k plates were weighed, so grams can be learned (train plates) and checked (test plates). |
| Biggest remaining error? | Guessing the camera distance from one photo (31% → 20% with the true distance), and the fallback to a standard serving on odd measurements (Phase 2). |
| Will it work on phone photos? | Not proven yet: Phase 3 tests 10–20 weighed phone meals. |

---

### Tóm tắt (tiếng Việt)

Mô-đun Python: **ảnh bữa ăn → món gì → bao nhiêu gam → bao nhiêu kcal**. YOLO11n tìm món (25 lớp), MobileSAM vẽ viền,
diện tích (cm²) × gam/cm² ra gam, rồi tra bảng ra kcal. Kết quả hiện tại trên 49 đĩa Nutrition5k (đã cân): sai số gam trung vị
**31%**, sai số calo trung bình **114 kcal**. Trọng số mô hình (`*.pt`) không để trong git. Người mới nên đọc theo mục
"Learning path" ở trên, bắt đầu từ `docs/guides/project_explorer.html`. Quy tắc quan trọng nhất: **không chỉnh tham số dựa trên tập test**.
