"""Draft YOLO boxes for the Nutrition5k plates with OWLv2, prompted only with the foods each plate really has.

    python pipeline/tools/n5k_autolabel.py [--thr 0.15] [--sheet]

Writes data/nutrition5k/yolo/{train,test}/{images,labels} (YOLO format, our 28 class ids)
and data/nutrition5k/yolo/drafts.json (for the review page). Test boxes are drafts: a person must check them.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from n5k_data import class_grams, parse_dish_line  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "nutrition5k"
OUT = DATA / "yolo"
MODEL_ID = "google/owlv2-base-patch16-ensemble"
PROMPT = {
    "pizza": "a slice of pizza", "bacon": "a strip of bacon", "carrot": "sliced carrots", "broccoli": "broccoli",
    "white_rice": "white rice", "fried_rice": "fried rice", "chicken_breast": "pieces of cooked chicken",
    "chicken_thigh": "a cooked chicken thigh", "steak": "cooked beef", "pork_chop": "cooked pork",
    "baked_potato": "roasted potatoes", "green_beans": "green beans", "avocado": "avocado",
    "yeast_bread": "a slice of bread", "hash_brown": "hash browns", "waffle": "a waffle", "pasta": "pasta",
    "cabbage": "cabbage", "chips": "potato chips", "shrimp": "shrimp", "mashed_potatoes": "mashed potatoes",
}


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5) -> list[int]:
    order, keep = list(np.argsort(-scores)), []
    while order:
        i = order.pop(0)
        keep.append(i)
        rest = []
        for j in order:
            xx1, yy1 = max(boxes[i][0], boxes[j][0]), max(boxes[i][1], boxes[j][1])
            xx2, yy2 = min(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            a = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
            if inter / (a(boxes[i]) + a(boxes[j]) - inter + 1e-9) < iou:
                rest.append(j)
        order = rest
    return keep


def merge_portions(boxes, scores, gap_px: float = 15, min_best: float = 0.25):
    """Union boxes of one food that touch (within gap_px) into portion boxes, like VFN's one-box-per-portion labels.

    Returns [(box, best_score)] for groups whose best score >= min_best.
    """
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if a[0] - gap_px <= b[2] and b[0] - gap_px <= a[2] and a[1] - gap_px <= b[3] and b[1] - gap_px <= a[3]:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for g in groups.values():
        best = max(scores[i] for i in g)
        if best >= min_best:
            box = [min(boxes[i][0] for i in g), min(boxes[i][1] for i in g), max(boxes[i][2] for i in g), max(boxes[i][3] for i in g)]
            out.append((box, best))
    return sorted(out, key=lambda t: (t[0][1], t[0][0]))


def main() -> None:
    import cv2
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.15)
    ap.add_argument("--max-frac", type=float, default=0.5, help="drop boxes larger than this share of the photo (the plate)")
    ap.add_argument("--gap", type=float, default=15, help="merge same-food boxes closer than this (px)")
    ap.add_argument("--min-best", type=float, default=0.25, help="drop merged groups whose best score is lower")
    args = ap.parse_args()

    names = json.loads((REPO / "data" / "nutrition_density_table.json").read_text())
    cls_id = {k: int(v["yolo_id"]) for k, v in names.items()}
    dishes = {}
    for cafe in ("cafe1", "cafe2"):
        for line in (DATA / "metadata" / f"dish_metadata_{cafe}.csv").read_text().splitlines():
            d = parse_dish_line(line)
            if d:
                dishes[d.dish_id] = d
    sel = list(csv.DictReader((DATA / "selected.csv").open()))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(dev).eval()

    drafts = {}
    for n, s in enumerate(sel, 1):
        d = dishes[s["dish_id"]]
        foods = sorted(class_grams(d))
        src = DATA / "dishes" / d.dish_id / "rgb.png"
        img = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        queries = [PROMPT.get(c, c.replace("_", " ")) for c in foods]
        inp = proc(text=[queries], images=img, return_tensors="pt").to(dev)
        with torch.inference_mode():
            out = model(**inp)
        side = max(h, w)  # OWLv2 pads to a square; boxes come back in padded coordinates
        res = proc.post_process_grounded_object_detection(out, threshold=args.thr, target_sizes=[(side, side)])[0]
        b, sc, lb = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), res["labels"].cpu().numpy()
        items = []
        for k in range(len(foods)):
            idx = np.where(lb == k)[0]
            kept, kept_sc = [], []
            for i in [idx[j] for j in nms(b[idx], sc[idx])] if len(idx) else []:
                x1, y1, x2, y2 = (float(v) for v in np.clip(b[i], 0, [w, h, w, h]))
                if (x2 - x1) * (y2 - y1) / (w * h) > args.max_frac or x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                kept.append([x1, y1, x2, y2])
                kept_sc.append(float(sc[i]))
            for box, best in merge_portions(kept, kept_sc, args.gap, args.min_best):
                if (box[2] - box[0]) * (box[3] - box[1]) / (w * h) <= args.max_frac:
                    items.append({"cls": foods[k], "box": [round(v, 1) for v in box], "score": round(best, 3)})
        drafts[d.dish_id] = {"split": s["split"], "foods": foods, "w": w, "h": h, "items": items}

        split = s["split"]
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, OUT / split / "images" / f"{d.dish_id}.png")
        with (OUT / split / "labels" / f"{d.dish_id}.txt").open("w") as fh:
            for it in items:
                x1, y1, x2, y2 = it["box"]
                fh.write(f"{cls_id[it['cls']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        if n % 50 == 0:
            print(f"{n}/{len(sel)}", flush=True)

    (OUT / "drafts.json").write_text(json.dumps(drafts), encoding="utf-8")
    empty = sum(not v["items"] for v in drafts.values())
    print(f"plates {len(drafts)}, boxes {sum(len(v['items']) for v in drafts.values())}, plates with no box {empty}")


if __name__ == "__main__":
    main()
