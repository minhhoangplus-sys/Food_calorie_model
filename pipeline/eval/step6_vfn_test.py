"""Step 6: score the FROZEN detector once on the VFN TEST split (25 classes, 1,016 photos).

VFN has no grams, so this measures food finding only (plan Step 6):
 1. Detection: Precision, Recall, mAP50, mAP50-95 (Ultralytics val, same as Step 4 / Phase 1) on all photos and on
    the multi-item photos, split into multi-class (2+ different foods) and same-class (2+ boxes of one food).
 2. At the app's own settings (conf from model_meta = 0.15, agnostic NMS, IoU 0.7): 1-to-1 matching of app boxes to
    true boxes (IoU >= 0.5, class-agnostic), then per photo
        corrections = missed foods to add + extra boxes to delete + boxes with the wrong name,
    the confusion pairs, recall of small foods (< 5% of the photo), and the kcal error caused by detection alone when
    every box gets its standard serving (plan: "not the real weight error").

    python pipeline/eval/step6_vfn_test.py --split val    # dry run on VFN val (536), can be repeated
    python pipeline/eval/step6_vfn_test.py --split test   # ONCE: refuses to run again if its CSV exists

Writes reports/step6_vfn_<split>.csv (per photo) and reports/step6_vfn_<split>.md.
"""

from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

REPO = Path(__file__).resolve().parents[2]
DATASET = REPO.parent / "yolo_dataset_25"
SMALL = 0.05  # a true box smaller than 5% of the photo counts as a small food


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(preds: list, gts: list, thr: float = 0.5) -> dict[str, Any]:
    """preds: (class, xyxy, conf); gts: (class, xyxy). Greedy 1-to-1 by IoU, class-agnostic, then check the name."""
    pairs = sorted(((iou(p[1], g[1]), i, j) for i, p in enumerate(preds) for j, g in enumerate(gts)), reverse=True)
    used_p, used_g, correct, wrong, conf = set(), set(), 0, 0, []
    matched_g: dict[int, bool] = {}
    for v, i, j in pairs:
        if v < thr or i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        if preds[i][0] == gts[j][0]:
            correct += 1
            matched_g[j] = True
        else:
            wrong += 1
            conf.append((gts[j][0], preds[i][0]))
    missed, extra = len(gts) - len(used_g), len(preds) - len(used_p)
    return {"correct": correct, "wrong_label": wrong, "missed": missed, "extra": extra,
            "corrections": missed + extra + wrong, "confusions": conf, "found_gt": matched_g}


def image_kind(gt_classes: Sequence[int]) -> str:
    if len(gt_classes) < 2:
        return "single"
    return "same_class" if len(set(gt_classes)) == 1 else "multi_class"


def kcal_standard(names: Sequence[str], rows: dict[str, dict]) -> float:
    return float(sum(rows[n]["standard_serving_g"] * rows[n]["kcal_per_100g"] / 100 for n in names))


def guard_once(split: str, out_csv: Path) -> None:
    """The VFN test split is scored exactly once (AGENTS.md: Step 6 runs once)."""
    if split == "test" and out_csv.exists():
        raise SystemExit(f"{out_csv} exists: VFN test was already scored once. Not running again.")


def read_gt(label: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    if label.exists():
        for line in label.read_text().split("\n"):
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                out.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


def ultra_val(model, images: list[Path], tag: str, names: dict[int, str]) -> dict[str, Any]:
    """Ultralytics mAP on a list of photos (labels found by images/ -> labels/)."""
    import yaml

    run_dir = REPO / "runs" / "step6"
    run_dir.mkdir(parents=True, exist_ok=True)
    lst = run_dir / f"{tag}.txt"
    lst.write_text("\n".join(str(p) for p in images) + "\n")
    yml = run_dir / f"{tag}.yaml"
    yml.write_text(yaml.safe_dump({"path": str(run_dir), "train": str(lst), "val": str(lst), "names": names}))
    r = model.val(data=str(yml), split="val", imgsz=640, batch=16, iou=0.7, plots=(tag.endswith("_all")),
                  project=str(run_dir), name=tag, exist_ok=True, verbose=False)
    per = {names[int(c)]: (float(r.box.ap50[k]), float(r.box.ap[k])) for k, c in enumerate(r.box.ap_class_index)}
    return {"n": len(images), "P": float(r.box.mp), "R": float(r.box.mr), "mAP50": float(r.box.map50),
            "mAP50-95": float(r.box.map), "per_class": per}


def run(split: str, out_csv: Path) -> str:
    import cv2
    from ultralytics import YOLO

    from config_utils import load_config, paths_from_config
    from nutrition import NutritionTable
    from predict import yolo_kwargs

    cfg = load_config(None)  # the frozen app config
    paths = paths_from_config(cfg)
    import json

    conf = cfg["detection"]["conf_threshold"]
    if conf is None:
        conf = json.loads(Path(paths["model_meta"]).read_text())["recommended_conf_threshold"]
    table = NutritionTable(paths["nutrition_table"])
    names = {int(i): n for i, n in table.by_id.items()}
    model = YOLO(str(paths["yolo_weights"]))
    imgs = sorted((DATASET / "images" / split).glob("*"))

    # 2. App operating point, per photo
    rows, conf_pairs = [], collections.Counter()
    small_hit, big_hit = [], []
    per_cls = collections.defaultdict(lambda: [0, 0, 0])  # true boxes, found with right name, predicted boxes
    kind_of: dict[Path, str] = {}
    for p in imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gts = read_gt(DATASET / "labels" / split / f"{p.stem}.txt", w, h)
        res = model.predict(img, **yolo_kwargs(cfg["detection"], float(conf)))[0]
        preds = [(int(c), b.tolist(), float(s)) for c, b, s in
                 zip(res.boxes.cls.cpu().numpy(), res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
        m = match_image(preds, gts, 0.5)
        kind_of[p] = image_kind([g[0] for g in gts])
        conf_pairs.update((names[a], names[b]) for a, b in m["confusions"])
        for j, (c, b) in enumerate(gts):
            frac = (b[2] - b[0]) * (b[3] - b[1]) / (w * h)
            (small_hit if frac < SMALL else big_hit).append(int(m["found_gt"].get(j, False)))
            per_cls[names[c]][0] += 1
            per_cls[names[c]][1] += int(m["found_gt"].get(j, False))
        for c, _, _ in preds:
            per_cls[names[c]][2] += 1
        k_true = kcal_standard([names[g[0]] for g in gts], table.rows)
        k_pred = kcal_standard([names[q[0]] for q in preds], table.rows)
        rows.append({"image": p.name, "kind": kind_of[p], "n_true": len(gts), "n_pred": len(preds),
                     "correct": m["correct"], "wrong_label": m["wrong_label"], "missed": m["missed"],
                     "extra": m["extra"], "corrections": m["corrections"], "kcal_true_std": round(k_true, 1),
                     "kcal_pred_std": round(k_pred, 1)})
    with out_csv.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)

    # 1. Ultralytics mAP: all photos, multi-item, multi-class, same-class
    groups = {"all": imgs, "multi_item": [p for p in imgs if kind_of[p] != "single"],
              "multi_class": [p for p in imgs if kind_of[p] == "multi_class"],
              "same_class": [p for p in imgs if kind_of[p] == "same_class"],
              "single": [p for p in imgs if kind_of[p] == "single"]}
    det = {g: ultra_val(model, ps, f"{split}_{g}", names) for g, ps in groups.items() if ps}
    return report(split, det, rows, conf_pairs, small_hit, big_hit, per_cls, float(conf), paths["yolo_weights"].name)


def report(split, det, rows, conf_pairs, small_hit, big_hit, per_cls, conf, weights) -> str:
    n = len(rows)
    a = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    kerr = np.abs(a("kcal_pred_std") - a("kcal_true_std"))
    L = [f"# Step 6 — frozen detector on VFN {split.upper()} ({n} photos, 25 classes)", "",
         f"Model `{weights}` (app default). VFN has no grams: this scores **finding foods** only.", "",
         "## 1. Detection (Ultralytics val: all confidences, IoU 0.7, imgsz 640)", "",
         "| Photos | Count | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|"]
    label = {"all": "All", "multi_item": "Multi-item (2+ true boxes)", "multi_class": "– of which 2+ different foods",
             "same_class": "– of which 2+ boxes of one food", "single": "Single-item"}
    for g, d in det.items():
        L.append(f"| {label[g]} | {d['n']} | {d['P']:.3f} | {d['R']:.3f} | {d['mAP50']:.3f} | **{d['mAP50-95']:.3f}** |")
    pc = det["all"]["per_class"]
    worst = sorted(pc.items(), key=lambda kv: kv[1][1])
    L += ["", "Per food, mAP50-95 (lowest first): " + ", ".join(f"{c} {v[1]:.2f}" for c, v in worst), ""]
    L += [f"## 2. At the app's settings (confidence ≥ {conf}, agnostic NMS, IoU 0.7; match IoU ≥ 0.5)", "",
          f"- True boxes {int(a('n_true').sum())}, app boxes {int(a('n_pred').sum())}: right {int(a('correct').sum())}, "
          f"wrong name {int(a('wrong_label').sum())}, missed {int(a('missed').sum())}, extra {int(a('extra').sum())}.",
          f"- **Corrections per photo** (add missed + delete extra + rename wrong): mean **{a('corrections').mean():.2f}**; "
          f"photos needing none: {np.mean(a('corrections') == 0) * 100:.0f}%.",
          f"- Recall of small foods (< {int(SMALL * 100)}% of the photo): {np.mean(small_hit) * 100:.0f}% of {len(small_hit)} "
          f"vs larger foods {np.mean(big_hit) * 100:.0f}% of {len(big_hit)}.",
          f"- **kcal error from detection alone** (every box = its standard serving): mean {kerr.mean():.0f} kcal per photo "
          f"(true standard-serving kcal mean {a('kcal_true_std').mean():.0f}); median {np.median(kerr):.0f}; "
          f"photos with 0 kcal error {np.mean(kerr < 0.5) * 100:.0f}%. Not the real weight error.", "",
          "| Photo type | Photos | Corrections / photo | kcal error / photo |", "|---|---|---|---|"]
    for kd in ("single", "multi_class", "same_class"):
        sel = np.array([r["kind"] == kd for r in rows])
        if sel.any():
            L.append(f"| {kd} | {int(sel.sum())} | {a('corrections')[sel].mean():.2f} | {kerr[sel].mean():.0f} kcal |")
    L += ["", "Most common wrong names (true → app, count): "
          + ", ".join(f"{t} → {p} {k}" for (t, p), k in conf_pairs.most_common(10)), "",
          "| Food | True boxes | Found with right name | App boxes |", "|---|---|---|---|"]
    for c, (t, f, pb) in sorted(per_cls.items(), key=lambda kv: kv[1][1] / max(kv[1][0], 1)):
        if t:
            L.append(f"| {c} | {t} | {f / t * 100:.0f}% | {pb} |")
    L += ["", "Confusion matrix (all confidences, Ultralytics): `runs/step6/" + f"{split}_all/` (git-ignored)."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    a = ap.parse_args()
    out_csv = REPO / "reports" / f"step6_vfn_{a.split}.csv"
    guard_once(a.split, out_csv)
    md = run(a.split, out_csv)
    (REPO / "reports" / f"step6_vfn_{a.split}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
