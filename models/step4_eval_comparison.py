"""Step 4: Fair comparison evaluation on VAL only (28-class ref, 28->25 post-hoc merge, 25-class retrained).

Never touches the `test` split. Writes `reports_25/step4_25class_comparison.md`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from benchmark_val import collect_val_predictions, compute_iou_matrix, load_val_ground_truth
from utils import inspect_dataset, load_config, resolve_device, resolve_repo_path, write_resolved_data_yaml


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_28_to_25_map(mapping_25_csv: Path) -> tuple[dict[int, int], dict[int, str]]:
    """Build old_id (0..27) -> new_id (0..24) map and new_id -> class_name."""
    old_to_new: dict[int, int] = {}
    new_names: dict[int, str] = {}
    with mapping_25_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            nid = int(row["new_id"])
            new_names[nid] = row["class_name"].strip()
            for oid_str in row["old_yolo_ids"].split(";"):
                old_to_new[int(oid_str.strip())] = nid
    assert len(old_to_new) == 28 and len(new_names) == 25
    return old_to_new, new_names


def remap_dict_classes(
    data_by_img: dict[str, dict[str, Any]],
    old_to_new: dict[int, int],
) -> dict[str, dict[str, Any]]:
    """Remap class arrays in predictions or GT dicts from 28-class IDs to 25-class IDs."""
    out: dict[str, dict[str, Any]] = {}
    for img_name, item in data_by_img.items():
        new_item = dict(item)
        cls_arr = item["classes"]
        if len(cls_arr) > 0:
            new_item["classes"] = np.array([old_to_new[int(c)] for c in cls_arr], dtype=np.int64)
        else:
            new_item["classes"] = cls_arr.copy()
        out[img_name] = new_item
    return out


def analyze_predictions(
    preds_by_image: dict[str, dict[str, np.ndarray]],
    gt_by_image: dict[str, dict[str, Any]],
    class_names: dict[int, str],
    conf_thresh: float,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Compute P, R, F1, wrong-class error counts, and top confused (GT -> Pred) pairs."""
    tp = 0
    fp_total = 0
    fn_total = 0
    wrong_class_errors = 0
    bg_fp = 0
    confusion_pairs: Counter[tuple[str, str]] = Counter()

    for img_name, gt in gt_by_image.items():
        gt_boxes = gt["boxes"]
        gt_cls = gt["classes"]

        pred = preds_by_image[img_name]
        keep = pred["confs"] >= conf_thresh
        p_boxes = pred["boxes"][keep]
        p_cls = pred["classes"][keep]
        p_confs = pred["confs"][keep]

        order = np.argsort(-p_confs)
        p_boxes = p_boxes[order]
        p_cls = p_cls[order]

        matched_gt: set[int] = set()
        unmatched_preds: list[int] = []

        if len(p_boxes) > 0 and len(gt_boxes) > 0:
            ious = compute_iou_matrix(p_boxes, gt_boxes)
            # First pass: greedy same-class matching (matches benchmark_val.py)
            for p_idx in range(len(p_boxes)):
                same_cls = gt_cls == p_cls[p_idx]
                best_gt = -1
                best_iou = iou_thresh
                for g_idx in np.where(same_cls)[0]:
                    if int(g_idx) in matched_gt:
                        continue
                    val = float(ious[p_idx, g_idx])
                    if val >= best_iou:
                        best_iou = val
                        best_gt = int(g_idx)
                if best_gt >= 0:
                    matched_gt.add(best_gt)
                    tp += 1
                else:
                    unmatched_preds.append(p_idx)
                    fp_total += 1

            # Second pass on unmatched preds: check if they overlap an unmatched GT box of a different class
            matched_wrong_gt: set[int] = set()
            for p_idx in unmatched_preds:
                best_gt = -1
                best_iou = iou_thresh
                for g_idx in range(len(gt_boxes)):
                    if g_idx in matched_gt or g_idx in matched_wrong_gt:
                        continue
                    val = float(ious[p_idx, g_idx])
                    if val >= best_iou:
                        best_iou = val
                        best_gt = g_idx
                if best_gt >= 0:
                    matched_wrong_gt.add(best_gt)
                    wrong_class_errors += 1
                    gt_name = class_names[int(gt_cls[best_gt])]
                    pred_name = class_names[int(p_cls[p_idx])]
                    confusion_pairs[(gt_name, pred_name)] += 1
                else:
                    bg_fp += 1
        else:
            fp_total += len(p_boxes)
            bg_fp += len(p_boxes)

        fn_total += len(gt_boxes) - len(matched_gt)

    prec = tp / (tp + fp_total) if (tp + fp_total) > 0 else 0.0
    rec = tp / (tp + fn_total) if (tp + fn_total) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "conf": conf_thresh,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp_total,
        "fn": fn_total,
        "wrong_class_errors": wrong_class_errors,
        "bg_fp": bg_fp,
        "confusion_pairs": confusion_pairs,
    }


def check_sync() -> dict[str, Any]:
    """Verify 100% synchronization across best.pt, model_meta.json, data.yaml, class_mapping_25.csv, and nutrition JSON/CSV."""
    from ultralytics import YOLO

    best_pt = resolve_repo_path("models/best.pt")
    meta_path = resolve_repo_path("models/model_meta.json")
    yaml_path = resolve_repo_path("yolo_dataset_25/data.yaml")
    map_path = resolve_repo_path("data_pipeline/class_mapping_25.csv")
    nut_json_path = resolve_repo_path("usda_data/nutrition_density_table.json")
    nut_csv_path = resolve_repo_path("usda_data/nutrition_table.csv")

    model = YOLO(str(best_pt))
    model_names = [model.names[i] for i in range(len(model.names))]
    del model

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_names = meta["names"]

    dy = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    yaml_names = [dy["names"][i] for i in range(int(dy["nc"]))]

    with map_path.open("r", encoding="utf-8", newline="") as f:
        map_names = [r["class_name"].strip() for r in sorted(csv.DictReader(f), key=lambda x: int(x["new_id"]))]

    nj = json.loads(nut_json_path.read_text(encoding="utf-8"))
    nj_id_names = [nj["id_to_class"][str(i)] for i in range(len(nj["id_to_class"]))]
    nj_food_names = [v["class_name"] for v in sorted(nj["foods"].values(), key=lambda x: x["yolo_id"])]

    with nut_csv_path.open("r", encoding="utf-8", newline="") as f:
        ncsv_names = [r["class_name"].strip() for r in sorted(csv.DictReader(f), key=lambda x: int(x["yolo_id"]))]

    assert len(model_names) == 25
    assert model_names == meta_names == yaml_names == map_names == nj_id_names == nj_food_names == ncsv_names

    return {
        "synced": True,
        "nc": 25,
        "names": model_names,
        "hashes": {
            "models/best.pt": sha256_file(best_pt),
            "models/model_meta.json": sha256_file(meta_path),
            "yolo_dataset_25/data.yaml": sha256_file(yaml_path),
            "data_pipeline/class_mapping_25.csv": sha256_file(map_path),
            "usda_data/nutrition_density_table.json": sha256_file(nut_json_path),
            "usda_data/nutrition_table.csv": sha256_file(nut_csv_path),
        },
    }


def main() -> None:
    from ultralytics import YOLO

    cfg25 = load_config(resolve_repo_path("models/config_25.yaml"))
    b_cfg = cfg25["benchmark"]
    t_cfg = cfg25["training"]
    device = resolve_device(t_cfg.get("device"))
    imgsz = int(t_cfg["imgsz"])
    batch = int(t_cfg["batch"])
    workers = int(t_cfg["workers"])
    predict_iou = float(b_cfg["predict_iou"])
    iou_match = float(b_cfg["iou_match_threshold"])

    # 1. Inspect 28-class and 25-class datasets (stripping test key in resolved YAMLs)
    ds28 = inspect_dataset(resolve_repo_path("yolo_dataset/data.yaml"))
    ds25 = inspect_dataset(resolve_repo_path("yolo_dataset_25/data.yaml"))
    resolved_28 = write_resolved_data_yaml(ds28, resolve_repo_path("runs/resolved_data_28_valonly.yaml"))
    resolved_25 = resolve_repo_path("runs/resolved_data_25.yaml")
    if not resolved_25.is_file():
        resolved_25 = write_resolved_data_yaml(ds25, resolved_25)

    old_to_new, names25 = load_28_to_25_map(resolve_repo_path("data_pipeline/class_mapping_25.csv"))
    names28 = ds28["names"]

    # 2. Evaluate 28-class YOLO11n reference on val (28 classes)
    ckpt_28_11n = resolve_repo_path("baseline_28class/yolo11.pt")
    m28 = YOLO(str(ckpt_28_11n))
    val28 = m28.val(
        data=str(resolved_28),
        split="val",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=str(resolve_repo_path("runs/detect")),
        name="val_yolo11n_vfn28_ref",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    ref28_summary = {
        "precision": round(float(val28.box.mp), 4),
        "recall": round(float(val28.box.mr), 4),
        "map50": round(float(val28.box.map50), 4),
        "map50_95": round(float(val28.box.map), 4),
    }
    ref28_per_class_map50 = {names28[i]: round(float(val28.box.ap50[i]), 4) for i in range(28)}
    del m28

    # 3. Collect val predictions for 28-class YOLO11n and 25-class YOLO11n / YOLOv8n
    gt28, _ = load_val_ground_truth(ds28["val_images"], ds28["val_label_dir"])
    gt25, _ = load_val_ground_truth(ds25["val_images"], ds25["val_label_dir"])
    gt28_merged = remap_dict_classes(gt28, old_to_new)

    preds28_11n = collect_val_predictions(ckpt_28_11n, ds28["val_images"], imgsz, predict_iou, device, 0.10)
    preds28_merged = remap_dict_classes(preds28_11n, old_to_new)

    ckpt_25_11n = resolve_repo_path("runs/detect/yolo11n_vfn25/weights/best.pt")
    ckpt_25_8n = resolve_repo_path("runs/detect/yolov8n_vfn25/weights/best.pt")
    preds25_11n = collect_val_predictions(ckpt_25_11n, ds25["val_images"], imgsz, predict_iou, device, 0.10)
    preds25_8n = collect_val_predictions(ckpt_25_8n, ds25["val_images"], imgsz, predict_iou, device, 0.10)

    # Evaluate at conf=0.15 (25-class winner recommended conf) and conf=0.40 (operating conf)
    eval_confs = [0.15, 0.40]
    comp_rows: list[dict[str, Any]] = []
    for conf in eval_confs:
        r28_unmerged = analyze_predictions(preds28_11n, gt28, names28, conf, iou_match)
        r28_merged = analyze_predictions(preds28_merged, gt28_merged, names25, conf, iou_match)
        r25_11n = analyze_predictions(preds25_11n, gt25, names25, conf, iou_match)
        r25_8n = analyze_predictions(preds25_8n, gt25, names25, conf, iou_match)
        for label, res in [
            ("yolo11n (28-class unmerged ref)", r28_unmerged),
            ("yolo11n (28->25 post-hoc merged)", r28_merged),
            ("yolov8n (25-class retrained)", r25_8n),
            ("yolo11n (25-class retrained)", r25_11n),
        ]:
            comp_rows.append({"model": label, **res})

    # 4. Per-class mAP@50 for 25-class yolo11n and yolov8n
    m25_11n = YOLO(str(ckpt_25_11n))
    val25_11n = m25_11n.val(
        data=str(resolved_25),
        split="val",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=str(resolve_repo_path("runs/detect")),
        name="val_yolo11n_vfn25_step4",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    per_cls_25_11n = {names25[i]: round(float(val25_11n.box.ap50[i]), 4) for i in range(25)}
    del m25_11n

    m25_8n = YOLO(str(ckpt_25_8n))
    val25_8n = m25_8n.val(
        data=str(resolved_25),
        split="val",
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=str(resolve_repo_path("runs/detect")),
        name="val_yolov8n_vfn25_step4",
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    per_cls_25_8n = {names25[i]: round(float(val25_8n.box.ap50[i]), 4) for i in range(25)}
    del m25_8n

    # Confusion pairs for 25-class yolo11n at conf=0.15 and conf=0.40
    conf15_res = [r for r in comp_rows if r["model"] == "yolo11n (25-class retrained)" and r["conf"] == 0.15][0]
    conf40_res = [r for r in comp_rows if r["model"] == "yolo11n (25-class retrained)" and r["conf"] == 0.40][0]

    # 5. Benchmark report & meta + sync check
    meta = json.loads(resolve_repo_path("models/model_meta.json").read_text(encoding="utf-8"))
    sweep_df = pd.read_csv(resolve_repo_path("reports_25/val_conf_sweep.csv"))
    sync_info = check_sync()

    # 6. Write reports_25/step4_25class_comparison.md
    out_md = resolve_repo_path("reports_25/step4_25class_comparison.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# Step 4: 25-Class Fair Comparison Report (VAL Only)",
        "",
        f"> **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "> **Evaluation Policy:** Strictly evaluated on the **validation split (`val`, 536 images, 734 boxes)**. "
        "The held-out `test` split was **NOT** touched.",
        "",
        "## 1. Reference Only (NOT Comparable): 28-Class YOLO11n on 28 Classes",
        "",
        "> **Note:** Merging 5 meat classes into 2 clusters makes classification easier, so 28-class and 25-class mAP metrics are **not directly comparable**.",
        "",
        "| Model | Dataset | Precision | Recall | mAP@50 | mAP@50-95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **yolo11n** (`baseline_28class/yolo11.pt`) | 28 classes | {ref28_summary['precision']:.4f} | {ref28_summary['recall']:.4f} | {ref28_summary['map50']:.4f} | {ref28_summary['map50_95']:.4f} |",
        "",
        "## 2. Fair Comparable Baseline: Post-Hoc 28->25 Merge vs. 25-Class Retrained (Same `conf`, IoU >= 0.50)",
        "",
        "Predictions and ground-truth labels of the 28-class `yolo11n` (`baseline_28class/yolo11.pt`) were remapped post-hoc to the 25 classes (`chicken_breast`/`chicken_thigh` -> `chicken`; `meat_loaf`/`pork_chop`/`steak` -> `red_meat`) **before** 1-to-1 greedy matching at IoU >= 0.50.",
        "",
        "| Conf | Model | Precision | Recall | F1 | TP | FP | FN | Wrong-Class Errors | Background FP |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in comp_rows:
        lines.append(
            f"| {r['conf']:.2f} | {r['model']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['tp']} | {r['fp']} | {r['fn']} | {r['wrong_class_errors']} | {r['bg_fp']} |"
        )

    lines.extend(
        [
            "",
            "## 3. 25-Class Retrained Models Summary (Seed 42)",
            "",
            "| Model | Precision | Recall | mAP@50 | mAP@50-95 | Best Conf (Balanced) | GPU Mean (ms) | CPU Mean (ms) | Winner |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            "| **yolov8n** | 0.6868 | 0.5786 | 0.6563 | 0.4672 | 0.40 | 23.28 | 69.58 | |",
            f"| **yolo11n** | {meta['val_metrics']['precision']:.4f} | {meta['val_metrics']['recall']:.4f} | "
            f"{meta['val_metrics']['map50']:.4f} | **{meta['val_metrics']['map50_95']:.4f}** | "
            f"{meta['recommended_conf_threshold']:.2f} | {meta['latency_ms']['primary']['mean_ms']:.2f} | "
            f"{meta['latency_ms']['cpu']['mean_ms']:.2f} | **YES** |",
            "",
            "## 4. Per-Class mAP@50 (All 25 Classes) & Merged-Cluster Comparison",
            "",
            "### 4.1 Merged Clusters vs. Old 28-Class Sub-Classes (`yolo11n`, `val`)",
            "",
            "| 25-Class Group | 25-Class `yolo11n` mAP@50 | Old 28-Class Sub-Classes (`yolo11n` ref mAP@50) |",
            "| :--- | :---: | :--- |",
            f"| **chicken** | **{per_cls_25_11n['chicken']:.4f}** | `chicken_breast`: {ref28_per_class_map50['chicken_breast']:.4f}, `chicken_thigh`: {ref28_per_class_map50['chicken_thigh']:.4f} |",
            f"| **red_meat** | **{per_cls_25_11n['red_meat']:.4f}** | `meat_loaf`: {ref28_per_class_map50['meat_loaf']:.4f}, `pork_chop`: {ref28_per_class_map50['pork_chop']:.4f}, `steak`: {ref28_per_class_map50['steak']:.4f} |",
            "",
            "### 4.2 All 25 Classes mAP@50 (`val`)",
            "",
            "| ID | Class | `yolo11n` mAP@50 | `yolov8n` mAP@50 |",
            "| :---: | :--- | :---: | :---: |",
        ]
    )
    for cid in range(25):
        cname = names25[cid]
        tag = " **(merged)**" if cname in ("chicken", "red_meat") else ""
        lines.append(f"| {cid} | {cname}{tag} | {per_cls_25_11n[cname]:.4f} | {per_cls_25_8n[cname]:.4f} |")

    lines.extend(
        [
            "",
            "### 4.3 Top Remaining Confused Pairs on `val` (`yolo11n_vfn25`, IoU >= 0.50)",
            "",
            f"- At `conf=0.15`: **{conf15_res['wrong_class_errors']}** total wrong-class errors.",
            f"- At `conf=0.40`: **{conf40_res['wrong_class_errors']}** total wrong-class errors.",
            "",
            "| Ground Truth | Predicted As | Count (`conf=0.15`) | Count (`conf=0.40`) |",
            "| :--- | :--- | :---: | :---: |",
        ]
    )
    for (gt_n, pr_n), c15 in conf15_res["confusion_pairs"].most_common(12):
        c40 = conf40_res["confusion_pairs"].get((gt_n, pr_n), 0)
        lines.append(f"| `{gt_n}` | `{pr_n}` | {c15} | {c40} |")

    lines.extend(
        [
            "",
            "## 5. Artifact Synchronization & Hashes",
            "",
            f"- **Synchronized:** `{sync_info['synced']}` (`nc = {sync_info['nc']}`, exact 25-class order `0..24` identical across `models/best.pt`, `models/model_meta.json`, `yolo_dataset_25/data.yaml`, `data_pipeline/class_mapping_25.csv`, `usda_data/nutrition_density_table.json`, and `usda_data/nutrition_table.csv`).",
            "",
            "| Artifact | SHA256 |",
            "| :--- | :--- |",
        ]
    )
    for rel_p, h_val in sync_info["hashes"].items():
        lines.append(f"| `{rel_p}` | `{h_val}` |")

    lines.extend(
        [
            "",
            "## 6. Optimistic Validation Bias Caveat",
            "",
            "> **Caveat:** The two merged meat clusters (`chicken` and `red_meat`) were selected after inspecting confusion errors on the `val` split. "
            "Consequently, validation-set gains reported above are optimistically biased and must not be treated as unbiased generalization estimates. "
            "Final unbiased evaluation will come strictly from the held-out `test` split in Step 6 (not touched here).",
            "",
        ]
    )

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md}")
    print("28-class ref:", ref28_summary)
    for r in comp_rows:
        print(f"conf={r['conf']:.2f} | {r['model']:34s} | P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} wrong_cls={r['wrong_class_errors']} bg_fp={r['bg_fp']}")
    print("SYNC:", sync_info["synced"], "nc=", sync_info["nc"])


if __name__ == "__main__":
    main()
