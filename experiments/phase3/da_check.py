"""SimpleFood45: is Depth Anything's camera distance / true distance still ~2.31 on a Samsung S22 Ultra?

True depth: the printed checkerboard (4x3 inner corners, 1.2 cm apart) gives the table plane's pose (OpenCV PnP).
The true depth of every pixel on that plane is computed, then the SAME ring pixels the app uses (plate_level, around
each food box, food masks left out) are read from both the true depth map and Depth Anything's map.
ratio = Depth Anything plate level / true plate level   (the app divides by da_distance_ratio = 2.312)
Read-only on the app: uses MealPredictor's models and functions, changes nothing.
"""
import csv, json, math, sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path("/home/tuan/code/group project/Food_calorie_model")
for _p in ("pipeline", "pipeline/tools", "pipeline/eval"):
    sys.path.insert(0, str(REPO / _p))
from predict import MealPredictor, _deduplicate, box_masks, expand_boxes, yolo_kwargs  # noqa: E402
from volume_estimator import plate_level  # noqa: E402

D = REPO / "data/simplefood45"
OUT = REPO / "reports/phase3"
meta = {r["file_name"]: r for r in csv.DictReader(open(D / "metadata.csv"))}
files = sorted((D / "images").glob("*.jpg"))
PATTERN, SQ = (4, 3), 1.2
obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQ

# --- 1. checkerboard corners in every photo
corners = {}
for p in files:
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    s = 0.5
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    # classic finder: the SB finder in this OpenCV build returned corners that do not fit a flat grid (~20 px off)
    ok, c = cv2.findChessboardCorners(small, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        c = np.ascontiguousarray((c.reshape(-1, 1, 2) / s), np.float32)
        c = cv2.cornerSubPix(g, c, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))
        o2 = np.ascontiguousarray(obj[:, :2], np.float32)
        H, _ = cv2.findHomography(o2, c.reshape(-1, 2))
        err = float(np.sqrt(((cv2.perspectiveTransform(o2.reshape(-1, 1, 2), H).reshape(-1, 2) - c.reshape(-1, 2)) ** 2).sum(1)).mean())
        if err < 2.0:   # keep only boards that fit a flat 4x3 grid
            corners[p.name] = c
print(f"checkerboard found (fit < 2 px) in {len(corners)}/{len(files)} photos", flush=True)

h, w = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE).shape
f_exif_169 = 23 * math.hypot(w, h) / 43.2666   # what the app uses (23 mm over this 16:9 frame)
f_exif_43 = 23 * math.hypot(w, w * 3 / 4) / 43.2666   # if 23 mm refers to the full 4:3 sensor

# --- 2. focal length from all boards together (principal point fixed at the centre, no lens distortion)
K0 = np.array([[f_exif_169, 0, w / 2], [0, f_exif_169, h / 2], [0, 0, 1]], np.float64)
flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
         cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
names = list(corners)
rms, K, dist, _, _ = cv2.calibrateCamera([obj] * len(names), [corners[n] for n in names], (w, h), K0.copy(), None, flags=flags)
f_cal = K[0, 0]
print(f"focal px: app (23mm, 16:9) {f_exif_169:.0f} | 23mm on 4:3 sensor {f_exif_43:.0f} | checkerboard fit {f_cal:.0f} (rms {rms:.2f} px)", flush=True)

# --- 3. app models: YOLO -> MobileSAM -> Depth Anything, exactly as predict() does
mp = MealPredictor()
det_cfg, vol_cfg = mp.cfg["detection"], mp.cfg["volume"]
ring = int(vol_cfg["ring_px"])
uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))

rows = []
for p in files:
    m = meta[p.name]
    food = m["label"] or "pizza"
    row = dict(photo=p.name, food=food, weight_g=m["weight_g"], board=int(p.name in corners))
    img = cv2.imread(str(p))
    det = mp.yolo.predict(img, **yolo_kwargs(det_cfg, mp.default_conf))[0]
    boxes = det.boxes.xyxy.cpu().numpy(); cls = det.boxes.cls.cpu().numpy().astype(int); sc = det.boxes.conf.cpu().numpy()
    row["detected"] = "|".join(f"{mp.yolo.names[c]}:{s:.2f}" for c, s in zip(cls, sc))
    if len(boxes) == 0 or p.name not in corners:
        rows.append(row); continue
    masks = mp.segmenter(img, expand_boxes(boxes, float(vol_cfg["box_expand"]), w, h)) if mp.segmenter else None
    if masks is None or len(masks) != len(boxes):
        masks = box_masks(boxes, w, h)
    masks = _deduplicate(masks, sc)
    depth = mp.depth(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    da_plate = float(np.median([plate_level(depth, boxes[i], masks, ring) for i in range(len(boxes))]))
    row["da_plate_cm"] = round(da_plate, 2)
    for tag, f in (("cal", f_cal), ("43", f_exif_43), ("app", f_exif_169)):
        Kf = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, corners[p.name], Kf, None)
        R, _ = cv2.Rodrigues(rvec)
        n = R[:, 2]; d0 = float(n @ tvec.ravel())           # plane: n . X = d0 (camera coordinates, cm)
        denom = (n[0] * (uu - w / 2) / f + n[1] * (vv - h / 2) / f + n[2])
        true_depth = d0 / denom                                # z-depth of the table plane at every pixel
        true_plate = float(np.median([plate_level(true_depth, boxes[i], masks, ring) for i in range(len(boxes))]))
        row[f"true_plate_cm_{tag}"] = round(true_plate, 2)
        row[f"ratio_{tag}"] = round(da_plate / true_plate, 3)
        row[f"height_cm_{tag}"] = round(abs(d0), 1)                     # camera height above the table
        row[f"tilt_deg_{tag}"] = round(math.degrees(math.acos(min(1, abs(n[2])))), 1)
    rows.append(row)
    print(p.name, food, row["detected"], "ratio", row["ratio_cal"], "tilt", row["tilt_deg_cal"], flush=True)

keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
with open(OUT / "da_check.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
json.dump(dict(f_cal=f_cal, f_app=f_exif_169, f_43=f_exif_43, rms=rms, boards=len(corners)), open(OUT / "da_check_meta.json", "w"))
