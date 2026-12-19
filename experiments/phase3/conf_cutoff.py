"""Low-confidence 'please check' cutoff test (training data only; N5k test and VFN test are never read).

Sets:
  hold40 : 40 N5k train plates held out of YOLO fine-tuning (seed 42) -> honest, overhead
  vfnval : VFN val 536 images (25-class labels) -> honest-ish (used only for early stopping), varied angles
  fit230 : the other 230 N5k train plates (YOLO trained on them -> optimistic, reference only)
Same YOLO settings as the app: best_n5k_25_clean.pt, conf 0.15, iou 0.70, agnostic NMS, imgsz 640.
A box is RIGHT if its food is correct:
  N5k: the class is on the plate's weighed ingredient list (mapped to 25 classes)
  VFN: it overlaps (IoU >= 0.5) a labelled box of the same class
"""
import csv, json, random, sys
from pathlib import Path

import numpy as np

REPO = Path("/home/tuan/code/group project/Food_calorie_model")
for _p in ("pipeline", "pipeline/tools", "pipeline/eval"):
    sys.path.insert(0, str(REPO / _p))
from n5k_data import INGR_TO_CLASS_25, class_grams, parse_dish_line  # noqa: E402
from ultralytics import YOLO  # noqa: E402

OUT = REPO / "reports/phase3"
N5K_IMG = REPO / "data/nutrition5k/yolo25/train/images"
VFN = REPO.parent / "yolo_dataset_25"

model = YOLO(str(REPO / "models/best_n5k_25_clean.pt"))
names = model.names
KW = dict(conf=0.15, iou=0.70, agnostic_nms=True, imgsz=640, verbose=False)

# --- N5k true foods per train plate
true_foods = {}
for cafe in ("cafe1", "cafe2"):
    for line in (REPO / "data/nutrition5k/metadata" / f"dish_metadata_{cafe}.csv").read_text(encoding="utf-8").splitlines():
        d = parse_dish_line(line)
        if d:
            true_foods[d.dish_id] = set(class_grams(d, INGR_TO_CLASS_25))

plates = sorted(N5K_IMG.glob("*.png"))
random.Random(42).shuffle(plates)
hold, fit = plates[:40], plates[40:]

rows = []  # set, image, food, conf, right, kind


def run_n5k(paths, tag):
    for p in paths:
        r = model.predict(str(p), **KW)[0]
        tf = true_foods[p.stem]
        for c, k in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            f = names[int(k)]
            rows.append((tag, p.stem, f, round(c, 4), int(f in tf), "right" if f in tf else "not_on_plate"))
        if len(r.boxes) == 0:
            rows.append((tag, p.stem, "", "", "", "no_box"))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def run_vfn():
    for p in sorted((VFN / "images/val").glob("*.jpg")):
        r = model.predict(str(p), **KW)[0]
        h, w = r.orig_shape
        gt = []
        lf = VFN / "labels/val" / (p.stem + ".txt")
        if lf.exists():
            for ln in lf.read_text().split("\n"):
                if ln.strip():
                    k, cx, cy, bw, bh = map(float, ln.split()[:5])
                    gt.append((int(k), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
        for box, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            ov = [(iou(box, g), gk) for gk, g in gt]
            same = any(o >= 0.5 and gk == int(k) for o, gk in ov)
            other = any(o >= 0.5 and gk != int(k) for o, gk in ov)
            kind = "right" if same else ("wrong_name" if other else "extra_box")
            rows.append(("vfnval", p.stem, names[int(k)], round(c, 4), int(same), kind))
        if len(r.boxes) == 0:
            rows.append(("vfnval", p.stem, "", "", "", "no_box"))


run_n5k(hold, "hold40")
run_n5k(fit, "fit230")
run_vfn()

with open(OUT / "conf_boxes.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["set", "image", "food", "conf", "right", "kind"])
    wr.writerows(rows)
print("boxes written:", len(rows))
