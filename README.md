# Food calorie model (Data Science part)

**Photo of a meal → which foods → grams of each → kcal.** USTH group project; the DS team builds this Python module,
the ICT team builds the web app around it (FastAPI + React).

```
photo ─► ① YOLO11n: find foods (25 classes) ─► ② MobileSAM: exact outline of each food
      ─► ③ area (cm²) × grams-per-cm² = grams  ─► ④ grams × kcal/100 g = kcal
```

Step ③ needs the size of one pixel in cm: `cm per pixel = camera distance / focal length`. The focal length comes
from the photo's EXIF lens; the camera distance is a **fixed 30 cm** (the app's camera screen tells the user to hold
the phone about 30 cm above the plate, pointing straight down). Depth Anything V2 (distance guessed from the photo)
is still an option (`camera.distance_source: depth_anything`) but is not used by default: on phones it was 2.3–5.5×
off depending on phone and scene (`reports/phase3_real_photos.md`).

## Where we are (2026-12-21)

| Part | Status |
|---|---|
| Step 1–2: VFN data audit, YOLO dataset (28 classes, later merged to 25) | ✅ |
| Step 3: nutrition + density table (USDA kcal) | ✅ `data/nutrition_density_table.json` (28c), `models/v1_25class/` (25c) |
| Step 4: YOLOv8n vs YOLO11n on VFN val | ✅ YOLO11n (`reports/val_benchmark_report.md`) |
| Step 5: calorie engine (area method, checked on Nutrition5k weighed plates) | ✅ |
| Phase 1: 25-class model + overhead fine-tune + clean Nutrition5k labels | ✅ (`reports/phase1_25class_report.md`) |
| Phase 2: fix outliers (gentler fallback, "needs review" flag) | ✅ (`reports/phase2_gentle_fallback.md`), now the app default |
| Phase 3: real phone photos | ✅ lens fix, low-confidence flag, Nutrition5k lens fix (grams per cm² were 1.78× too low), **app default now fixed 30 cm** (`reports/phase3_real_photos.md`, team brief `docs/guides/phase3_van_de_cho_nhom_vi.md`) |
| Phase 4: one-time final score on the 49 Nutrition5k test plates | ✅ (`reports/phase4_final_n5k.md`) |
| Step 6: one-time final score on VFN test | ✅ (`reports/step6_final_vfn.md`) |
| Phase 5 / Step 7: handover to ICT | ✅ package built by `handover/build_handover.py`; ICT self-check `pipeline/test_handover.py`; scorecard `reports/evaluation_results.md` |

## Current results

| | Score | Data |
|---|---|---|
| Food detection, mAP50-95 | **0.455** (VFN test, scored once) · 0.793 (Nutrition5k test) · 0.501 (VFN val) | 1,016 VFN photos · 49 overhead plates · 536 VFN photos |
| Corrections a user must make per photo | **0.86** (54% of photos need none; 2.2 on photos with 2+ different foods) | 1,016 VFN test photos |
| Grams, median error per plate | **19%** (61% of plates within ±25%; 18% with each plate's true distance) | 49 Nutrition5k test plates, weighed grams, lab camera on a stand (fixed 35.8 cm), scored once in Phase 4 |
| Grams on phone photos, median error | **36%** (signed −26%; 27% of photos within ±25%) | 33 photos of 7 weighed portions, 1 phone (Redmi 14C), 1 plate; app default (fixed 30 cm) |
| kcal, mean absolute error | **62 kcal** (true mean 187 kcal per plate) | same |
| Speed per photo | ~1.1 s CPU (MobileSAM 0.7 s) · ~0.1 s GPU | `reports/phase1_latency_*.json` |

Model: `best_n5k_25_clean.pt` (25-class YOLO11n fine-tuned on VFN + Nutrition5k train with hand-fixed labels).
Details: `reports/n5k_clean_labels_compare.md`. Context: the Nutrition5k paper's RGB-only model is ~26% kcal error.

The test-plate numbers above are the Phase 4 final score (app frozen first, scored once). They are lab numbers: on 33 weighed phone photos (1 phone) the same app gave 36% median error, because a hand-held phone's distance varies.
Phase 2 was measured on train plates only. On the 40 train plates the model never trained on (gentle fallback, agnostic NMS on):

| | Before Phase 2 | After Phase 2 |
|---|---|---|
| kcal mean absolute error | 97.6 | **67.5** |
| Plates more than 2× wrong | 4 | **2** |
| Foods given a standard serving instead of a measurement | 9 | **1** |

App default settings (`pipeline/pipeline_config.yaml`): `best_n5k_25_clean.pt`, `area_calibration_25_clean.json`,
`detection.agnostic_nms: true`, `mass.gentle_fallback: true`.

## Folder map

| Path | What |
|---|---|
| `Data_Preprocessing/` | Step 1–2 notebook: VFN audit, duplicate check, YOLO conversion |
| `Modeling/` | Step 4: `train_yolo.py`, `benchmark_val.py`, `config.yaml` (training settings) |
| `pipeline/predict.py` | **The app**: `predict_meal(image_path)` → JSON |
| `pipeline/segmenter.py`, `depth_estimator.py`, `camera_lens.py`, `area_mass.py`, `nutrition.py`, `config_utils.py` | the app's parts: ② outline, ③ lens, distance and grams, ④ kcal, settings reader |
| `pipeline/volume_estimator.py` | old 3D volume method (kept as an option, `--method volume`) + the plate-level helper |
| `pipeline/pipeline_config.yaml` | **app settings** (best setup) |
| `pipeline/configs/` | settings of earlier experiments, used by the reports: `_25_clean` / `_25_clean_agn` / `_25_clean_gentle` (Phase 1–2 comparisons), `_28` (old 28 classes) |
| `pipeline/tools/` | run-once data tools: Nutrition5k download, images, auto-boxes, review (`n5k_*.py`); 28 → 25 classes (`remap_25.py`, `build_dataset_25.py`) |
| `pipeline/eval/` | training, fitting and scoring tools: `finetune_n5k.py`, `fit_area.py`, `calibrate_density.py`, `eval_*.py`, `benchmark_latency.py` |
| `pipeline/tests/` | unit tests |
| `pipeline/test_handover.py` | ICT self-check: one command → PASS / FAIL (Step 7) |
| `handover/` | Step 7: `build_handover.py` (makes the ICT package), ICT README (Vietnamese), runtime `requirements.txt`, sample photo + expected result |
| `data/` | nutrition tables, learned grams-per-cm² (`area_calibration*.json`), `nutrition5k/` labels + README |
| `models/` | small metadata only; model weights (`*.pt`) are **not in git** (see Setup) |
| `reports/` | current results; `reports/phase3/` = Phase 3 result tables |
| `experiments/phase3/` | one-off Phase 3 test scripts |
| `docs/guides/` | visual guides for teammates (open the `.html` files in a browser) |

## Setup

```bash
pip install -r requirements-ds.txt
python -m unittest discover -s pipeline/tests      # run from Food_calorie_model/
```

Not in git (too big), put them next to the repo / in `models/`:

| File | Where from |
|---|---|
| `../yolo_dataset/` (VFN, YOLO format) | built from the raw VFN download by the `Data_Preprocessing` notebook; `../yolo_dataset_25/` by `pipeline/tools/build_dataset_25.py` |
| `models/best_v1_25class.pt` | GitHub Release `v1.0` of this repo |
| `models/best_n5k_25_clean.pt` | **GitHub Release `v1.1`** of this repo (the app default). SHA256 `b30b47712f5c3010b68c6451e8f48dc1a89f485aa469ae8d8cc2f0a26cd8f6e6` |
| `models/mobile_sam.pt` | Ultralytics assets (MobileSAM) |
| Depth Anything V2 | only for `--method volume` or `distance_source: depth_anything`: downloaded automatically from Hugging Face on first use |
| Nutrition5k photos | `python pipeline/tools/n5k_download.py` then `n5k_build_images.py` (see `data/nutrition5k/README.md`) |

## Run

```bash
python pipeline/predict.py --image path/to/photo.jpg                 # photo -> JSON (foods, grams, kcal), best setup
python pipeline/test_handover.py                                     # self-check on the sample photo -> PASS / FAIL
python handover/build_handover.py                                    # ICT package -> dist/food_calorie_module/ + .zip (~44 MB)
```

**Handover to ICT (Step 7).** ICT gets the zip, not this repo: 7 app `.py` files + config, the 2 models, 4 small
JSON tables, the self-check, a sample photo (Nutrition5k, CC BY 4.0) with its expected result, a Vietnamese README
(`handover/README_ICT.md`) and `reports/evaluation_results.md`. The build runs the self-check inside the built copy and
writes no zip if it fails. `VERSION.txt` in the package records the git commit and SHA-256 of every model file.
Backend use: `from pipeline.predict import predict_meal` (fixed 2026-12-21: this import used to fail with
`No module named 'segmenter'`). New optional argument `camera_distance_cm` (default: config, 30 cm).

Re-measure on Nutrition5k (fit on train plates only, then score):

```bash
C=pipeline/pipeline_config.yaml
python pipeline/eval/eval_nutrition5k.py --config $C --tag _area25clean_pre --no-summary
python pipeline/eval/fit_area.py --csv reports/step5_n5k_dishes_area25clean_pre.csv --config $C
python pipeline/eval/eval_nutrition5k.py --config $C --tag _area25clean
```

## Rules we follow

- **No leakage:** train/fit only on train data (VFN train/val, Nutrition5k train). Nutrition5k test (49 plates) is scored, never tuned on.
  VFN test is scored **once**, at the very end.
- Keep the tests green; add a test before new logic.
- Report every number with its data and sample size.

## Output (what ICT receives)

Full field table for ICT (Vietnamese): `handover/README_ICT.md` §5. The plan's `volume_cm3` field is not output (area method).


Per food: `food_name`, `bbox`, `confidence`, `estimated_mass_g`, `kcal`, `volume_source`, `fallback_reason`, `needs_review`, ...
Per meal: `items`, `total_calories`, `needs_review`, `review_reasons`, `camera_distance_cm`, `focal_px`, `focal_source`, `lens_mm_35`, ...

**Phone lens (Phase 3 fix, 2026-12-19).** The lens turns pixels into cm. It is taken from, in order:
`predict_meal(path, lens_mm_35=...)` if the caller knows it (`focal_source: "given"`) → the photo file's
35 mm-equivalent lens (`"exif"`) → 70° across the **long** side of the photo (`"assumed"`). Before this fix the
70° went on the width, which is the short side of a portrait photo, so portrait areas came out ~1.8× too big.
Messenger/Zalo and re-saving a photo remove the lens info, so ICT should pass the **original** file (resizing is
fine, cropping is not). Real phone check (Redmi 14C, lens read 27 mm; card + 38 cm photo measured 26.6–27.2 mm).
Nutrition5k train results unchanged (landscape photos, no lens info).

| `volume_source` | Meaning |
|---|---|
| `area` | grams measured from the photo |
| `fallback` | could not measure, a standard serving is used (`needs_review` = true) |
| `duplicate` | an empty extra box of a food already counted: **0 g**, show it hidden or not at all |

`needs_review` = true when a food uses a standard serving, when a very small portion was kept as measured, when its
grams-per-cm² is a guess (16 foods with no weighed plates), when YOLO's confidence for that food is below 0.6
(`detection.review_conf`; the user should confirm the food name), or (only with `distance_source: depth_anything`) when the camera distance is outside 18-75 cm (then every food). The app should then ask the user to check (Small / Standard / Large or grams).
The 0.6 cutoff (Phase 3, 2026-12-19) was picked on VFN val 536: it flags 58% of wrong-food boxes and 14% of right ones;
about 4 in 10 wrong-food boxes are confident (above 0.6) and are not caught.
Note for ICT (Vietnamese): `docs/guides/ict_output_fields_vi.md`. Whole-project overview in Vietnamese (also in the ICT zip): `docs/guides/tong_quan_du_an_vi.md`.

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
| Biggest remaining error? | The camera distance: one photo can't tell it. We assume 30 cm and tell the user how to hold the phone; if they hold it at 25 or 35 cm, grams are off by about ±30% (area grows with distance²). Users can correct with Small / Standard / Large. |
| Why a fixed 30 cm and not Depth Anything? | Depth Anything's distance on phones was 2.3–5.5× off and did not follow the real distance. Its 31% on our phone photos only came from two errors cancelling (it also needed the old, wrong grams-per-cm²). Fixed 30 cm: 36%, with every step physically correct. |
| Will it work on phone photos? | Partly checked: 33 photos of 7 weighed portions on 1 phone: median gram error 36%. Rice and broccoli come out ~30% low, fried egg ~2× too high. |

---

### Tóm tắt (tiếng Việt)

Mô-đun Python: **ảnh bữa ăn → món gì → bao nhiêu gam → bao nhiêu kcal**. YOLO11n tìm món (25 lớp), MobileSAM vẽ viền,
diện tích (cm²) × gam/cm² ra gam, rồi tra bảng ra kcal. Kết quả hiện tại trên 49 đĩa Nutrition5k (đã cân): sai số gam trung vị
**31%**, sai số calo trung bình **114 kcal** (trước Giai đoạn 2). Giai đoạn 2 (trên đĩa train) giảm sai số calo 97.6 → 67.5 kcal và thêm cờ `needs_review` ("vui lòng kiểm tra"). Trọng số mô hình (`*.pt`) không để trong git. Người mới nên đọc theo mục
"Learning path" ở trên, bắt đầu từ `docs/guides/project_explorer.html`. Quy tắc quan trọng nhất: **không chỉnh tham số dựa trên tập test**.
