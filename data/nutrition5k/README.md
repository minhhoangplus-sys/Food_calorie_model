# Nutrition5k subset (319 overhead plates with weighed grams)

**Nutrition5k** (Google, CC BY 4.0, https://github.com/google-research-datasets/Nutrition5k) has overhead photos
of real cafeteria plates where every ingredient was **weighed**. VFN has no grams, so we use Nutrition5k to
(1) learn/check grams per food and (2) teach YOLO to see food from straight above.

We keep only plates from the official depth split where **≥ 90% of the plate's weight** is one of our 28 VFN classes:
**319 plates — train 270, test 49.**

## Get the photos (not stored in git, ~173 MB)

Run from `Food_calorie_model/`:

```bash
python pipeline/tools/n5k_download.py        # downloads the 319 plates (rgb.png + depth_raw.png) from Google's public bucket
python pipeline/tools/n5k_build_images.py    # copies each plate photo into yolo/{train,test}/images (labels untouched)
```

Afterwards `yolo/train` and `yolo/test` are ready-to-use YOLO folders (28 class ids, same order as `yolo_dataset/data.yaml`).

## What is in git

| Path | What |
|---|---|
| `selected.csv` | the 319 plates: dish_id, split (train/test), share of weight that maps to our classes |
| `dish_ids/` | Google's official depth train/test split lists |
| `metadata/dish_metadata_cafe{1,2}.csv` | Google's ingredient list per plate with **weighed grams** and kcal |
| `yolo/train/labels/` | boxes for 270 train plates: drawn by **OWLv2**, then the 39 bad plates fixed by hand (see below) |
| `yolo/test/labels/` | boxes for 49 test plates, **corrected by hand by our team** (2026-12-02) |
| `yolo/drafts.json` | OWLv2's draft boxes for all 319 plates (input of the review page) |
| `yolo/review_test.html` | the page used to review/correct the test boxes |
| `yolo/n5k_test_reviewed.json` | the team's exported corrections; `pipeline/tools/n5k_apply_review.py` turns it into `yolo/test/labels/` |
| `yolo/test/REVIEWED` | marker: every test plate was reviewed |
| `yolo/review_train_fix.html` | the page used to fix the 26 incomplete train plates |
| `yolo/n5k_train_fix_reviewed.json` | the team's exported train fixes (26 plates, 61 boxes, 28-class names) |

Ingredient name → our class mapping: `INGR_TO_CLASS` in `pipeline/tools/n5k_data.py`
(e.g. "grilled chicken" → chicken_breast, "beef" → steak, "potatoes" → baked_potato).

## Train label fix (2026-12-11)

The first version of `yolo/train/labels/` (commit b21440c) had OWLv2 mistakes on **39 of 270 train plates**:
**14 empty label files** (food on the photo, no box) and **25 plates where a visible food had no box** or a box had the
wrong name / covered two foods. Training on them teaches YOLO that real food is background.

| Plates | Fix |
|---|---|
| 13 empty plates | boxes redrawn by a teammate (one class corrected: `dish_1562873155` baked_beans → green_beans) |
| 26 plates (25 incomplete + `dish_1561407208`, the 14th empty one) | reviewed by hand in `yolo/review_train_fix.html` → `yolo/n5k_train_fix_reviewed.json`; 6 were already right |
| 231 plates | unchanged (OWLv2 boxes, every food boxed) |

Labelling rules used: one box per food per plate; a food mixed through another (rice grains on steak, chopped broccoli
in a chicken salad) gets no box of its own: the pile is boxed as the main food by weight; foods too small to see are not boxed.
Effect (same training recipe, 25 classes): Nutrition5k test mAP50-95 0.722 → 0.793, VFN val 0.507 → 0.501
(`reports/n5k_clean_labels_compare.md`).

## Rules

- **Train plates**: may be used for training / fitting.
- **Test plates**: score only, never train or tune on them.
- Depth: `depth_raw.png` is uint16, 1 m = 10000, 0 = no reading. Camera ≈ 36 cm above the plate, 640×480.

---

### Tóm tắt (tiếng Việt)

Nutrition5k là bộ ảnh chụp đĩa ăn **từ trên xuống**, mỗi nguyên liệu đều **được cân (gram)**. Ta chọn 319 đĩa
(270 train, 49 test) mà ≥ 90% khối lượng thuộc 28 món của mình. Ảnh **không** để trong git: chạy
`n5k_download.py` rồi `n5k_build_images.py` (lệnh ở trên) để tải và dựng lại thư mục ảnh YOLO.
Nhãn hộp có sẵn trong git: train do OWLv2 vẽ tự động rồi **39 đĩa lỗi đã được sửa tay** (2026-12-11, xem mục "Train label fix"), test do nhóm sửa tay. Đĩa **test chỉ dùng để chấm điểm**,
không dùng để huấn luyện.
