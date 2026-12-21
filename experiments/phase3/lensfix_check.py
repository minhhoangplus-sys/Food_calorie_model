"""Check the Nutrition5k lens fix (2026-12-20): N5k FoV 69.4 deg -> 54.9 deg, g/cm2 refit on TRAIN plates.

 1. N5k TRAIN plates (270): app with OLD lens + OLD g/cm2 vs NEW lens + NEW g/cm2. Should be the same grams
    (the error cancelled on N5k). Test plates are skipped (locked until Phase 4).
 2. Friend 1 photos (33, Redmi 14C): OLD vs NEW g/cm2, with distance = Depth Anything / fixed 30 cm / card (true).

Run from Food_calorie_model/. Writes reports/phase3/lensfix_n5k_train.csv and reports/phase3/lensfix_friend.csv.
"""
import csv
import os
import statistics as st
import sys

PIPE = os.path.abspath("pipeline")
for p in (PIPE, PIPE + "/tools", PIPE + "/eval"):
    sys.path.insert(0, p)
from area_mass import AreaModel  # noqa: E402
from n5k_data import N5K_FOV_DEG  # noqa: E402
from predict import MealPredictor, _repo_path  # noqa: E402

OLD_FOV = 69.4
mp = MealPredictor()  # app default config (25-class clean model, gentle fallback, agnostic NMS)
OLD = AreaModel(_repo_path("data/area_calibration_25_clean.json"), mp.table.rows)
NEW = AreaModel(_repo_path("data/area_calibration_25_clean_lensfix.json"), mp.table.rows)
cam = mp.cfg["camera"]


def grams(path, am, fov, src, dist=None):
    mp.area_model = am
    cam["fov_deg"], cam["distance_source"] = fov, src
    if dist is not None:
        cam["camera_distance_cm"] = dist
    o = mp.predict(path)
    return sum(it["estimated_mass_g"] for it in o["items"]), o


def summary(errs):
    a = [abs(e) for e in errs]
    return f"median |err| {st.median(a):.1f}%, signed {st.median(errs):+.1f}%, within 25% {100 * sum(x <= 25 for x in a) / len(a):.0f}%"


# 1. N5k train plates (no EXIF -> the app uses fov_deg on the long side, as eval_nutrition5k does)
N5K = "data/nutrition5k"
sel = [r for r in csv.DictReader(open(N5K + "/selected.csv")) if r["split"] == "train"]
rows, diffs = [], []
for r in sel:
    img = f"{N5K}/dishes/{r['dish_id']}/rgb.png"
    g_old, _ = grams(img, OLD, OLD_FOV, "depth_anything")
    g_new, _ = grams(img, NEW, N5K_FOV_DEG, "depth_anything")
    d = 100 * (g_new - g_old) / g_old if g_old else 0.0
    diffs.append(d)
    rows.append(dict(dish_id=r["dish_id"], old_g=round(g_old, 1), new_g=round(g_new, 1), diff_pct=round(d, 2)))
with open("reports/phase3/lensfix_n5k_train.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print(f"N5k train plates {len(rows)}: grams new vs old, max |diff| {max(abs(x) for x in diffs):.2f}%, "
      f"plates changed > 1%: {sum(abs(x) > 1 for x in diffs)}", flush=True)

# 2. Friend 1 photos (EXIF lens is read from the photo; fov_deg is not used)
D = "real_photo_index /new-picture"
log = {r["new_name"]: r for r in csv.DictReader(open(D + "/rename_log.csv"))}
MED = st.median(float(r["camera_height_cm_from_card"]) for r in log.values()
                if r["camera_height_cm_from_card"] and not r["new_name"].startswith("empty"))
rows, errs = [], {}
for name, r in sorted(log.items()):
    if name.startswith("empty"):
        continue
    true_g = float(r["grams"])
    card = float(r["camera_height_cm_from_card"]) if r["camera_height_cm_from_card"] else MED
    row = dict(photo=name, food=r["food"], true_g=true_g, card_dist_cm=card)
    for cal_tag, am in (("old", OLD), ("new", NEW)):
        for d_tag, src, dist in (("da", "depth_anything", None), ("f30", "fixed", 30.0), ("card", "fixed", card)):
            g, o = grams(os.path.join(D, name), am, 70, src, dist)
            k = f"{cal_tag}_{d_tag}"
            row[k + "_g"] = round(g, 1)
            row[k + "_err_pct"] = round(100 * (g - true_g) / true_g, 1)
            errs.setdefault(k, []).append(row[k + "_err_pct"])
            if cal_tag == "new" and d_tag == "card":
                row["items_new_card"] = ";".join(f"{it['food_name']}:{it['volume_source']}:{it['estimated_mass_g']:.0f}g"
                                                 for it in o["items"])
    rows.append(row)
    print(name, true_g, {k: row[k] for k in row if k.endswith("_g")}, flush=True)
with open("reports/phase3/lensfix_friend.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("\nFriend 1, 33 photos:")
for k, e in errs.items():
    print(f"  {k:9s} {summary(e)}")
foods = sorted({r["food"] for r in rows})
print("\nPer food, median signed error (new g/cm2):")
for f in foods:
    sub = [r for r in rows if r["food"] == f]
    print(f"  {f:16s} n={len(sub)}  card {st.median(r['new_card_err_pct'] for r in sub):+.0f}%  "
          f"f30 {st.median(r['new_f30_err_pct'] for r in sub):+.0f}%  da {st.median(r['new_da_err_pct'] for r in sub):+.0f}%  "
          f"(old card {st.median(r['old_card_err_pct'] for r in sub):+.0f}%)")
