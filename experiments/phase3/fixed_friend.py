"""Friend 1 (Redmi 14C, 33 photos): grams with Depth Anything distance vs fixed 25/30/35 cm vs true (card) distance."""
import csv, sys, glob, os
sys.path.insert(0, "/home/tuan/code/group project/Food_calorie_model/pipeline")
from predict import MealPredictor
D = "/home/tuan/code/group project/Food_calorie_model/real_photo_index /new-picture"
log = {r["new_name"]: r for r in csv.DictReader(open(D + "/rename_log.csv"))}
import statistics
MED = statistics.median(float(r["camera_height_cm_from_card"]) for r in log.values() if r["camera_height_cm_from_card"] and not r["new_name"].startswith("empty"))
mp = MealPredictor()
cam = mp.cfg["camera"]
rows = []
for name, r in sorted(log.items()):
    if name.startswith("empty"):
        continue
    true_g = float(r["grams"]); true_d = float(r["camera_height_cm_from_card"]) if r["camera_height_cm_from_card"] else MED
    row = dict(photo=name, food=r["food"], true_g=true_g, true_dist_cm=true_d)
    for tag, src, dist in [("da", "depth_anything", None), ("f25", "fixed", 25), ("f30", "fixed", 30), ("f35", "fixed", 35), ("card", "fixed", true_d)]:
        cam["distance_source"] = src
        if dist is not None:
            cam["camera_distance_cm"] = dist
        o = mp.predict(os.path.join(D, name))
        g = sum(it["estimated_mass_g"] for it in o["items"])
        row[f"{tag}_dist"] = round(o.get("camera_distance_cm", float("nan")), 1)
        row[f"{tag}_g"] = round(g, 1)
        row[f"{tag}_err_pct"] = round(100 * (g - true_g) / true_g, 1)
    rows.append(row)
    print(name, true_g, {k: row[k] for k in row if k.endswith("_g")}, flush=True)
with open("/home/tuan/code/group project/Food_calorie_model/reports/phase3/fixed_friend.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
