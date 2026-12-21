# Phase 3 experiment scripts (one-off, kept for the record)

These made the numbers in `reports/phase3_real_photos.md`. Outputs are in `reports/phase3/`. They are not part of
the app and not covered by `pipeline/tests`. Paths are absolute to the author's machine — edit them before running.
Data they need is NOT in git: friend photos (`real_photo_index /`, private), `data/simplefood45/`, `data/fpb/`,
Nutrition5k (`pipeline/tools/n5k_download.py`).

| Script | What | Output |
|---|---|---|
| `find_card.py`, `card2.py` | find the bank card (8.6×5.4 cm) in the friend photos → true camera height | `cards_orig.json` |
| `strip_gps.py` | remove GPS from JPEG EXIF in place, pixels untouched | — |
| `run_real.py`, `viz_real.py` | friend photos: old app (A0), lens fix (A1), card scale (C) | `real_results.csv`, `real_raw.json` |
| `conf_cutoff.py`, `analyze.py`, `analyze2.py` | YOLO confidence cutoff on N5k train (40 holdout + 230) and VFN val 536 | `conf_boxes.csv` |
| `corners.py`, `da_check.py` | SimpleFood45: checkerboard pose vs Depth Anything distance (same ring pixels as the app) | `da_check.csv`, `da_check_meta.json` |
| `fixed_friend.py` | friend photos: Depth Anything vs fixed 25/30/35 cm vs true distance | `fixed_friend.csv` |
| `dpro_check.py` | Apple Depth Pro vs true distance (Samsung + Redmi) | `dpro_check.csv` |
| `lensfix_check.py` | N5k lens fix (69.4° → 54.9°): N5k train old vs new grams; friend photos old vs new g/cm² | `lensfix_n5k_train.csv`, `lensfix_friend.csv` |

Note: in this OpenCV build `findChessboardCornersSB` returned corners that do not fit a flat grid; `da_check.py`
uses the classic `findChessboardCorners` and keeps boards whose homography fit is < 2 px (112/120).
