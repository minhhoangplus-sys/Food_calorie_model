"""Apple Depth Pro vs true camera distance, at the same ring pixels the app uses (plate_level around food boxes).

Samsung S22 (SimpleFood45, 111 photos): true = table-plane depth from the checkerboard (da_check.csv, true_plate_cm_43).
Redmi 14C (friend, 33 photos): true = camera height from the bank card (rename_log.csv; 2 fries photos use the median).
raw      : Depth Pro's own metres (it also guesses the lens)
lensfix  : raw x (real focal px / Depth Pro's focal guess)  -- metric depth scales with the focal length
"""
import csv, os, statistics, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

REPO = Path("/home/tuan/code/group project/Food_calorie_model")
for _p in ("pipeline", "pipeline/tools", "pipeline/eval"):
    sys.path.insert(0, str(REPO / _p))
from predict import MealPredictor, _deduplicate, box_masks, expand_boxes, yolo_kwargs  # noqa: E402
from volume_estimator import plate_level  # noqa: E402

S = Path("/home/tuan/code/group project/Food_calorie_model/reports")
proc = AutoImageProcessor.from_pretrained("apple/DepthPro-hf")
dp = AutoModelForDepthEstimation.from_pretrained("apple/DepthPro-hf").to("cuda").eval()
mp = MealPredictor()
det_cfg, vol_cfg = mp.cfg["detection"], mp.cfg["volume"]
ring = int(vol_cfg["ring_px"])

jobs = []  # (set, path, true_cm, real_focal_px, da_plate_cm)
for r in csv.DictReader(open(S / "phase3/da_check.csv")):
    if r.get("ratio_43"):
        jobs.append(("samsung", REPO / "data/simplefood45/images" / r["photo"], float(r["true_plate_cm_43"]), 2657.9, float(r["da_plate_cm"]), r["food"]))
D = REPO / "real_photo_index /new-picture"
log = [r for r in csv.DictReader(open(D / "rename_log.csv")) if not r["new_name"].startswith("empty")]
med = statistics.median(float(r["camera_height_cm_from_card"]) for r in log if r["camera_height_cm_from_card"])
da_friend = {r["photo"]: r["da_plate_cm"] for r in csv.DictReader(open(S / "phase3/real_results.csv"))}
for r in log:
    t = float(r["camera_height_cm_from_card"]) if r["camera_height_cm_from_card"] else med
    da = da_friend.get(r["new_name"], "")
    jobs.append(("redmi", D / r["new_name"], t, 3187.1, float(da) if da else None, r["food"]))

rows = []
for st, p, true_cm, f_real, da_plate, food in jobs:
    img = cv2.imread(str(p)); h, w = img.shape[:2]
    det = mp.yolo.predict(img, **yolo_kwargs(det_cfg, mp.default_conf))[0]
    boxes = det.boxes.xyxy.cpu().numpy(); sc = det.boxes.conf.cpu().numpy()
    if len(boxes) == 0:
        rows.append(dict(set=st, photo=p.name, food=food, true_cm=true_cm)); continue
    masks = mp.segmenter(img, expand_boxes(boxes, float(vol_cfg["box_expand"]), w, h)) if mp.segmenter else None
    if masks is None or len(masks) != len(boxes):
        masks = box_masks(boxes, w, h)
    masks = _deduplicate(masks, sc)
    t0 = time.time()
    inp = proc(images=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = dp(**inp)
    post = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
    torch.cuda.synchronize(); sec = time.time() - t0
    depth = post["predicted_depth"].float().cpu().numpy() * 100.0
    f_est = float(post["focal_length"])
    plate = float(np.median([plate_level(depth, boxes[i], masks, ring) for i in range(len(boxes))]))
    row = dict(set=st, photo=p.name, food=food, true_cm=round(true_cm, 2), dpro_raw_cm=round(plate, 2),
               dpro_focal_est=round(f_est), real_focal=round(f_real), dpro_lensfix_cm=round(plate * f_real / f_est, 2),
               da_app_cm=round(da_plate / 2.312, 2) if da_plate else "", gpu_s=round(sec, 2))
    rows.append(row)
    print(st, p.name, food, "true", row["true_cm"], "raw", row["dpro_raw_cm"], "lensfix", row["dpro_lensfix_cm"], "DA app", row["da_app_cm"], flush=True)

keys = list(max(rows, key=len))
with open(S / "phase3/dpro_check.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
