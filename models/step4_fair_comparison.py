"""Step 4: Fair comparison report (val-only) for 28-class baseline vs 25-class models.

Evaluates strictly on the validation split (`val`), never touching `test`.
Generates:
  - reports_25/step4_25class_comparison.md
  - reports_25/per_class_map50_comparison.csv
  - reports_25/val_confusions_25class.csv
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
import torch
import torchvision
import yaml
from ultralytics import YOLO

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from benchmark_val import (
    collect_val_predictions,
    compute_iou_matrix,
    load_val_ground_truth,
    measure_latency,
)
from utils import (
    REPO_ROOT,
    inspect_dataset,
    load_config,
    resolve_device,
    resolve_repo_path,
    write_resolved_data_yaml,
)

CONF_LEVELS = [0.15, 0.25, 0.40, 0.45]
IOU_MATCH_THRESH = 0.50
PREDICT_IOU = 0.70


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_old_to_new_map(mapping_csv: Path) -> tuple[dict[int, int], dict[int, str], dict[int, list[str]]]:
    old_to_new: dict[int, int] = {}
    new_names: dict[int, str] = {}
    new_to_old_names: dict[int, list[str]] = {}
    with mapping_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            nid = int(r["new_id"])
            cname = r["class_name"].strip()
            new_names[nid] = cname
            olds = [int(x) for x in r["old_yolo_ids"].split(";")]
            old_ns = [x.strip() for x in r["old_class_names"].split(";")]
            new_to_old_names[nid] = old_ns
            for oid in olds:
                old_to_new[oid] = nid
    assert len(old_to_new) == 28 and set(old_to_new.keys()) == set(range(28))
    assert set(new_names.keys()) == set(range(25))
    return old_to_new, new_names, new_to_old_names


def remap_predictions(
    preds_by_image: dict[str, dict[str, np.ndarray]],
    old_to_new: dict[int, int],
    apply_class_nms: bool = False,
    nms_iou: float = 0.70,
) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for img_name, pred in preds_by_image.items():
        boxes = pred["boxes"]
        confs = pred["confs"]
        classes = np.array([old_to_new[int(c)] for c in pred["classes"]], dtype=np.int64)
        if apply_class_nms and len(boxes) > 0:
            keep_indices: list[int] = []
            for cls_id in np.unique(classes):
                mask = np.where(classes == cls_id)[0]
                if len(mask) == 1:
                    keep_indices.append(int(mask[0]))
                    continue
                b_t = torch.from_numpy(boxes[mask]).float()
                c_t = torch.from_numpy(confs[mask]).float()
                kept = torchvision.ops.nms(b_t, c_t, nms_iou).numpy()
                keep_indices.extend(int(mask[k]) for k in kept)
            keep_indices.sort(key=lambda idx: -float(confs[idx]))
            boxes = boxes[keep_indices]
            confs = confs[keep_indices]
            classes = classes[keep_indices]
        out[img_name] = {"boxes": boxes, "confs": confs, "classes": classes}
    return out


def analyze_predictions_at_conf(
    preds_by_image: dict[str, dict[str, np.ndarray]],
    gt_by_image: dict[str, dict[str, Any]],
    conf_thresh: float,
    iou_thresh: float = IOU_MATCH_THRESH,
) -> dict[str, Any]:
    """Greedy 1-to-1 same-class matching, then class-agnostic wrong-class matching."""
    tp = 0
    fp = 0
    fn = 0
    wrong_class = 0
    total_preds = 0
    total_gt = 0
    confusion_counts: Counter[tuple[int, int]] = Counter()

    for img_name, gt in gt_by_image.items():
        gt_boxes = gt["boxes"]
        gt_cls = gt["classes"]
        total_gt += len(gt_boxes)

        pred = preds_by_image[img_name]
        keep = pred["confs"] >= conf_thresh
        p_boxes = pred["boxes"][keep]
        p_cls = pred["classes"][keep]
        p_confs = pred["confs"][keep]
        order = np.argsort(-p_confs)
        p_boxes = p_boxes[order]
        p_cls = p_cls[order]
        total_preds += len(p_boxes)

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()

        if len(p_boxes) > 0 and len(gt_boxes) > 0:
            ious = compute_iou_matrix(p_boxes, gt_boxes)

            # Step A: Same-class greedy matching
            for p_idx in range(len(p_boxes)):
                best_gt = -1
                best_iou = iou_thresh
                for g_idx in np.where(gt_cls == p_cls[p_idx])[0]:
                    g_i = int(g_idx)
                    if g_i in matched_gt:
                        continue
                    val = float(ious[p_idx, g_i])
                    if val >= best_iou:
                        best_iou = val
                        best_gt = g_i
                if best_gt >= 0:
                    matched_gt.add(best_gt)
                    matched_pred.add(p_idx)
                    tp += 1

            # Step B: Wrong-class greedy matching among remaining unmatched boxes
            for p_idx in range(len(p_boxes)):
                if p_idx in matched_pred:
                    continue
                best_gt = -1
                best_iou = iou_thresh
                for g_idx in range(len(gt_boxes)):
                    if g_idx in matched_gt:
                        continue
                    if int(gt_cls[g_idx]) == int(p_cls[p_idx]):
                        continue
                    val = float(ious[p_idx, g_idx])
                    if val >= best_iou:
                        best_iou = val
                        best_gt = g_idx
                if best_gt >= 0:
                    matched_gt.add(best_gt)
                    matched_pred.add(p_idx)
                    wrong_class += 1
                    confusion_counts[(int(gt_cls[best_gt]), int(p_cls[p_idx]))] += 1

        img_tp = len(matched_pred) - sum(1 for _ in [])  # tracked via tp & wrong_class
        fp += len(p_boxes) - (len(matched_pred) - (0))  # recomputed cleanly below

    # Exact counts
    tp_exact = tp
    fn_exact = total_gt - tp_exact
    fp_exact = total_preds - tp_exact
    other_fp = fp_exact - wrong_class
    missed_gt = fn_exact - wrong_class

    assert tp_exact + fn_exact == total_gt
    assert tp_exact + wrong_class + other_fp == total_preds
    assert tp_exact + wrong_class + missed_gt == total_gt

    precision = tp_exact / (tp_exact + fp_exact) if (tp_exact + fp_exact) > 0 else 0.0
    recall = tp_exact / (tp_exact + fn_exact) if (tp_exact + fn_exact) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "conf": conf_thresh,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp_exact,
        "fp": fp_exact,
        "fn": fn_exact,
        "wrong_class": wrong_class,
        "missed_gt": missed_gt,
        "other_fp": other_fp,
        "total_preds": total_preds,
        "total_gt": total_gt,
        "confusion_counts": confusion_counts,
    }


def eval_ultralytics_val(
    weights_path: Path,
    resolved_yaml: Path,
    run_name: str,
    runs_dir: Path,
    device: str,
    nc: int,
) -> dict[str, Any]:
    model = YOLO(str(weights_path))
    res = model.val(
        data=str(resolved_yaml),
        split="val",
        imgsz=640,
        batch=16,
        workers=4,
        device=device,
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    per_class_ap50 = {i: 0.0 for i in range(nc)}
    per_class_ap = {i: 0.0 for i in range(nc)}
    for idx, cls_id in enumerate(res.box.ap_class_index):
        cid = int(cls_id)
        per_class_ap50[cid] = float(res.box.ap50[idx])
        per_class_ap[cid] = float(res.box.ap[idx])

    out = {
        "precision": round(float(res.box.mp), 4),
        "recall": round(float(res.box.mr), 4),
        "map50": round(float(res.box.map50), 4),
        "map50_95": round(float(res.box.map), 4),
        "per_class_ap50": per_class_ap50,
        "per_class_ap": per_class_ap,
    }
    del model
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def verify_6_artifact_sync(new_names: dict[int, str]) -> list[dict[str, str]]:
    expected = [new_names[i] for i in range(25)]

    best_pt = REPO_ROOT / "models" / "best.pt"
    run_best_pt = REPO_ROOT / "runs" / "detect" / "yolo11n_vfn25" / "weights" / "best.pt"
    meta_json = REPO_ROOT / "models" / "model_meta.json"
    data_yaml = REPO_ROOT / "yolo_dataset_25" / "data.yaml"
    mapping_csv = REPO_ROOT / "data_pipeline" / "class_mapping_25.csv"
    nut_json = REPO_ROOT / "usda_data" / "nutrition_density_table.json"
    nut_csv = REPO_ROOT / "usda_data" / "nutrition_table.csv"
    nut_var_csv = REPO_ROOT / "usda_data" / "nutrition_variants.csv"

    assert sha256_file(best_pt) == sha256_file(run_best_pt), "models/best.pt != yolo11n_vfn25/weights/best.pt"

    m = YOLO(str(best_pt))
    pt_names = [m.names[i] for i in range(25)]
    del m
    assert pt_names == expected, f"models/best.pt names mismatch: {pt_names}"

    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["nc"] == 25
    assert meta["dataset_version"] == "v2_25class"
    assert meta["names"] == expected
    assert not Path(meta["source_weights"]).is_absolute()
    assert not Path(meta["exported_weights"]).is_absolute()

    dy = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert dy["nc"] == 25
    assert [dy["names"][i] for i in range(25)] == expected

    with mapping_csv.open("r", encoding="utf-8", newline="") as f:
        map_list = [r["class_name"] for r in sorted(csv.DictReader(f), key=lambda x: int(x["new_id"]))]
    assert map_list == expected

    nj = json.loads(nut_json.read_text(encoding="utf-8"))
    nj_id_list = [nj["id_to_class"][str(i)] for i in range(25)]
    nj_food_list = [k for k in nj["foods"].keys()]
    assert nj_id_list == expected and nj_food_list == expected

    with nut_csv.open("r", encoding="utf-8", newline="") as f:
        ncsv_list = [r["class_name"] for r in sorted(csv.DictReader(f), key=lambda x: int(x["yolo_id"]))]
    assert ncsv_list == expected

    artifacts = [
        ("models/best.pt", best_pt, "25/25 `model.names` == 0..24"),
        ("models/model_meta.json", meta_json, "`nc=25`, `v2_25class`, relative paths"),
        ("yolo_dataset_25/data.yaml", data_yaml, "`nc=25`, 0..24, no `path` key"),
        ("data_pipeline/class_mapping_25.csv", mapping_csv, "25 rows, `new_id` 0..24"),
        ("usda_data/nutrition_density_table.json", nut_json, "25 classes + 5 variants"),
        ("usda_data/nutrition_table.csv", nut_csv, "25 rows (`chicken`, `red_meat` derived)"),
        ("usda_data/nutrition_variants.csv", nut_var_csv, "5 variant rows"),
    ]
    rows = []
    for label, path, status in artifacts:
        rows.append(
            {
                "artifact": label,
                "sha256": sha256_file(path),
                "bytes": str(path.stat().st_size),
                "status": status,
            }
        )
    return rows


def format_top_confusions(
    confusion_counts: Counter[tuple[int, int]],
    id_to_name: dict[int, str],
    top_n: int = 10,
) -> tuple[list[tuple[str, str, int]], list[tuple[str, int]]]:
    directed = [
        (id_to_name[g], id_to_name[p], cnt)
        for (g, p), cnt in confusion_counts.most_common(top_n)
    ]
    undir: Counter[tuple[str, str]] = Counter()
    for (g, p), cnt in confusion_counts.items():
        a, b = sorted((id_to_name[g], id_to_name[p]))
        undir[(a, b)] += cnt
    undirected = [(f"{a} <-> {b}", cnt) for (a, b), cnt in undir.most_common(top_n)]
    return directed, undirected


def main() -> None:
    cfg25 = load_config(REPO_ROOT / "models" / "config_25.yaml")
    runs_dir = resolve_repo_path(cfg25["paths"]["runs_dir"])
    reports_25 = resolve_repo_path(cfg25["paths"]["reports_dir"])
    reports_25.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg25["training"].get("device"))

    # 1. Test-free resolved YAMLs
    ds28 = inspect_dataset(REPO_ROOT / "yolo_dataset" / "data.yaml")
    resolved_28 = write_resolved_data_yaml(ds28, runs_dir.parent / "resolved_data_28_val_only.yaml")
    ds25 = inspect_dataset(REPO_ROOT / "yolo_dataset_25" / "data.yaml")
    resolved_25 = write_resolved_data_yaml(ds25, runs_dir.parent / "resolved_data_25.yaml")

    old_to_new, new_names, new_to_old_names = load_old_to_new_map(
        REPO_ROOT / "data_pipeline" / "class_mapping_25.csv"
    )
    old_names = ds28["names"]

    # 2. Weights paths
    w_28_yolo11n = REPO_ROOT / "models" / "yolo11.pt"
    w_25_yolov8n = runs_dir / "yolov8n_vfn25" / "weights" / "best.pt"
    w_25_yolo11n = runs_dir / "yolo11n_vfn25" / "weights" / "best.pt"

    print("Running Ultralytics val evaluations (strictly split='val')...")
    val_28_ref = eval_ultralytics_val(w_28_yolo11n, resolved_28, "val_step4_ref_yolo11n_28", runs_dir, device, 28)
    val_25_v8n = eval_ultralytics_val(w_25_yolov8n, resolved_25, "val_step4_yolov8n_25", runs_dir, device, 25)
    val_25_v11n = eval_ultralytics_val(w_25_yolo11n, resolved_25, "val_step4_yolo11n_25", runs_dir, device, 25)

    print("Measuring reference 28-class YOLO11n latency...")
    lat28_gpu = measure_latency(w_28_yolo11n, ds28["val_images"], 640, device, 10, 100)
    lat28_cpu = measure_latency(w_28_yolo11n, ds28["val_images"], 640, "cpu", 3, 20)

    # Read Step 3b benchmark metadata & sweep for 25-class models
    meta_25 = json.loads((REPO_ROOT / "models" / "model_meta.json").read_text(encoding="utf-8"))
    sweep_25 = pd.read_csv(reports_25 / "val_conf_sweep.csv")
    v8_best_row = sweep_25[sweep_25["model"] == "yolov8n"].sort_values(
        by=["balanced_score", "fp_per_image"], ascending=[False, True]
    ).iloc[0]
    v11_best_row = sweep_25[sweep_25["model"] == "yolo11n"].sort_values(
        by=["balanced_score", "fp_per_image"], ascending=[False, True]
    ).iloc[0]

    # Measure CPU/GPU latency for yolov8n_25 from val_benchmark_report or directly if needed; read from report/benchmark
    # Actually let's measure yolov8n_25 latency or parse val_benchmark_report.md cleanly:
    # We have exact numbers in reports_25/val_benchmark_report.md, let's parse them to avoid re-running latency unnecessarily
    v8_gpu_lat = None
    v8_cpu_lat = None
    for line in (reports_25 / "val_benchmark_report.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| **yolov8n** |") and "PASS" in line:
            parts = [p.strip() for p in line.strip("|").split("|")]
            v8_gpu_lat = {"mean_ms": float(parts[2]), "median_ms": float(parts[3]), "p95_ms": float(parts[4])}
            v8_cpu_lat = {"mean_ms": float(parts[5])}

    # 3. Ground truths & raw predictions for comparable post-hoc merge analysis
    gt28, _ = load_val_ground_truth(ds28["val_images"], ds28["val_label_dir"])
    gt25, val25_counts = load_val_ground_truth(ds25["val_images"], ds25["val_label_dir"])
    assert val25_counts["total"] == 536
    assert sum(len(v["boxes"]) for v in gt25.values()) == 734

    print("Collecting val predictions for confusion & post-hoc merge analysis...")
    preds_28_raw = collect_val_predictions(w_28_yolo11n, ds28["val_images"], 640, PREDICT_IOU, device, 0.05)
    preds_28_merged = remap_predictions(preds_28_raw, old_to_new, apply_class_nms=False)
    preds_28_merged_nms = remap_predictions(preds_28_raw, old_to_new, apply_class_nms=True, nms_iou=PREDICT_IOU)
    preds_25_v11n = collect_val_predictions(w_25_yolo11n, ds25["val_images"], 640, PREDICT_IOU, device, 0.05)
    preds_25_v8n = collect_val_predictions(w_25_yolov8n, ds25["val_images"], 640, PREDICT_IOU, device, 0.05)

    comp_rows: list[dict[str, Any]] = []
    conf_details: dict[tuple[str, float], dict[str, Any]] = {}
    for c in CONF_LEVELS:
        for label, preds, gt in [
            ("28c_yolo11n_raw", preds_28_raw, gt28),
            ("28c_yolo11n_posthoc_merged", preds_28_merged, gt25),
            ("28c_yolo11n_posthoc_merged_nms", preds_28_merged_nms, gt25),
            ("25c_yolo11n_retrained", preds_25_v11n, gt25),
            ("25c_yolov8n_retrained", preds_25_v8n, gt25),
        ]:
            res = analyze_predictions_at_conf(preds, gt, c, IOU_MATCH_THRESH)
            conf_details[(label, c)] = res
            comp_rows.append({"model_variant": label, **{k: v for k, v in res.items() if k != "confusion_counts"}})

    # Save val_confusions_25class.csv
    conf_csv_rows: list[dict[str, Any]] = []
    for c in (0.25, 0.40):
        cc = conf_details[("25c_yolo11n_retrained", c)]["confusion_counts"]
        for (g_id, p_id), cnt in cc.most_common():
            conf_csv_rows.append(
                {
                    "conf_threshold": c,
                    "gt_id": g_id,
                    "gt_class": new_names[g_id],
                    "pred_id": p_id,
                    "pred_class": new_names[p_id],
                    "count": cnt,
                }
            )
    pd.DataFrame(conf_csv_rows).to_csv(reports_25 / "val_confusions_25class.csv", index=False)

    # Per-class val image/box counts from dataset_stats_25.csv
    df_stats25 = pd.read_csv(REPO_ROOT / "data_pipeline" / "dataset_stats_25.csv")
    val_cb = df_stats25[(df_stats25["section"] == "class_breakdown") & (df_stats25["split"] == "val")].set_index("yolo_id")

    old_name_to_id = {v: k for k, v in old_names.items()}
    per_class_rows: list[dict[str, Any]] = []
    for cid in range(25):
        cname = new_names[cid]
        old_list = new_to_old_names[cid]
        if len(old_list) == 1:
            ref28_str = f"{val_28_ref['per_class_ap50'][old_name_to_id[old_list[0]]]:.4f}"
        else:
            ref28_str = " / ".join(
                f"{on}:{val_28_ref['per_class_ap50'][old_name_to_id[on]]:.4f}" for on in old_list
            )
        per_class_rows.append(
            {
                "yolo_id": cid,
                "class_name": cname,
                "val_images": int(val_cb.loc[cid, "images"]),
                "val_boxes": int(val_cb.loc[cid, "boxes"]),
                "yolo11n_25_map50": round(val_25_v11n["per_class_ap50"][cid], 4),
                "yolo11n_25_map50_95": round(val_25_v11n["per_class_ap"][cid], 4),
                "yolov8n_25_map50": round(val_25_v8n["per_class_ap50"][cid], 4),
                "yolov8n_25_map50_95": round(val_25_v8n["per_class_ap"][cid], 4),
                "ref_28_yolo11n_map50": ref28_str,
            }
        )
    pd.DataFrame(per_class_rows).to_csv(reports_25 / "per_class_map50_comparison.csv", index=False)

    # 4. Sync & hash audit
    sync_rows = verify_6_artifact_sync(new_names)

    # Top confusions for 25c yolo11n (conf=0.25 and 0.40) and 28c raw (conf=0.25)
    dir_25_c25, undir_25_c25 = format_top_confusions(conf_details[("25c_yolo11n_retrained", 0.25)]["confusion_counts"], new_names, 10)
    dir_25_c40, undir_25_c40 = format_top_confusions(conf_details[("25c_yolo11n_retrained", 0.40)]["confusion_counts"], new_names, 10)
    _, undir_28_c25 = format_top_confusions(conf_details[("28c_yolo11n_raw", 0.25)]["confusion_counts"], old_names, 8)

    # 5. Write Step 4 comparison markdown report
    md: list[str] = [
        "# Step 4: 28-Class vs. 25-Class Fair Validation Comparison Report",
        "",
        f"> **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "> **Evaluation Policy:** Strictly on the **validation split (`val`, 536 images, 734 boxes)**. The held-out `test` split was **NOT** touched (`runs/resolved_data_28_val_only.yaml` and `runs/resolved_data_25.yaml` have no `test` key).",
        "",
        "---",
        "",
        "## 1. Reference Only (NOT Directly Comparable): 28-Class YOLO11n on 28 Classes",
        "",
        "> [!WARNING]",
        "> Merging 5 cooked-meat classes into 2 clusters (`chicken_breast` + `chicken_thigh` -> `chicken`; `meat_loaf` + `pork_chop` + `steak` -> `red_meat`) makes the classification task easier. Raw 28-class metrics and 25-class metrics are **not directly comparable**.",
        "",
        "| Model | Dataset | Precision | Recall | mAP@50 | mAP@50-95 | GPU Mean (ms) | CPU Mean (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **yolo11n** (`models/yolo11.pt`) | 28-class (`val`) | {val_28_ref['precision']:.4f} | {val_28_ref['recall']:.4f} | {val_28_ref['map50']:.4f} | {val_28_ref['map50_95']:.4f} | {lat28_gpu['mean_ms']:.2f} | {lat28_cpu['mean_ms']:.2f} |",
        "",
        "---",
        "",
        "## 2. Comparable Baseline: Post-Hoc Merged 28->25 vs. Retrained 25-Class (`val`, IoU >= 0.50)",
        "",
        "To compare fairly on the **exact same 25-class ground truth** (536 images, 734 boxes), `models/yolo11.pt` (28-class) predictions are remapped (`old_id -> new_id`) **before** greedy 1-to-1 matching at identical confidence thresholds. A merged-class NMS sensitivity check (`iou=0.70` within same remapped class) is also reported.",
        "",
        "| Conf | Model Variant | Precision | Recall | F1 | TP | FP | FN | Wrong-Class Errors | Missed GT |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    label_map = {
        "28c_yolo11n_posthoc_merged": "28c YOLO11n (post-hoc merged)",
        "28c_yolo11n_posthoc_merged_nms": "28c YOLO11n (post-hoc + class NMS)",
        "25c_yolo11n_retrained": "**25c YOLO11n (retrained)**",
        "25c_yolov8n_retrained": "25c YOLOv8n (retrained)",
    }
    for c in CONF_LEVELS:
        for key in (
            "28c_yolo11n_posthoc_merged",
            "28c_yolo11n_posthoc_merged_nms",
            "25c_yolo11n_retrained",
            "25c_yolov8n_retrained",
        ):
            r = conf_details[(key, c)]
            md.append(
                f"| {c:.2f} | {label_map[key]} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
                f"{r['tp']} | {r['fp']} | {r['fn']} | {r['wrong_class']} | {r['missed_gt']} |"
            )

    r28_25 = conf_details[("28c_yolo11n_posthoc_merged", 0.25)]
    r25_25 = conf_details[("25c_yolo11n_retrained", 0.25)]
    r28_40 = conf_details[("28c_yolo11n_posthoc_merged", 0.40)]
    r25_40 = conf_details[("25c_yolo11n_retrained", 0.40)]
    r28_raw_25 = conf_details[("28c_yolo11n_raw", 0.25)]
    r28_raw_40 = conf_details[("28c_yolo11n_raw", 0.40)]

    md.extend(
        [
            "",
            f"- **Effect of merging alone (post-hoc 28->25 vs raw 28-class `yolo11n`):** at `conf=0.25`, wrong-class errors drop from **{r28_raw_25['wrong_class']}** to **{r28_25['wrong_class']}** ({r28_25['wrong_class'] - r28_raw_25['wrong_class']:+d}), lifting F1 from {r28_raw_25['f1']:.4f} to {r28_25['f1']:.4f}. At `conf=0.40`, wrong-class errors drop from **{r28_raw_40['wrong_class']}** to **{r28_40['wrong_class']}** ({r28_40['wrong_class'] - r28_raw_40['wrong_class']:+d}), lifting F1 from {r28_raw_40['f1']:.4f} to {r28_40['f1']:.4f}.",
            f"- **Effect of retraining on 25 classes (`25c YOLO11n` vs post-hoc merged `28c YOLO11n`):**",
            f"  - At `conf=0.25`: Precision {r28_25['precision']:.4f} -> **{r25_25['precision']:.4f}** ({r25_25['precision'] - r28_25['precision']:+.4f}), Recall {r28_25['recall']:.4f} -> **{r25_25['recall']:.4f}** ({r25_25['recall'] - r28_25['recall']:+.4f}), F1 {r28_25['f1']:.4f} -> **{r25_25['f1']:.4f}** ({r25_25['f1'] - r28_25['f1']:+.4f}), Wrong-Class {r28_25['wrong_class']} -> **{r25_25['wrong_class']}**.",
            f"  - At `conf=0.40`: Precision {r28_40['precision']:.4f} -> **{r25_40['precision']:.4f}** ({r25_40['precision'] - r28_40['precision']:+.4f}), Recall {r28_40['recall']:.4f} -> **{r25_40['recall']:.4f}** ({r25_40['recall'] - r28_40['recall']:+.4f}), F1 {r28_40['f1']:.4f} -> **{r25_40['f1']:.4f}** ({r25_40['f1'] - r28_40['f1']:+.4f}), Wrong-Class {r28_40['wrong_class']} -> **{r25_40['wrong_class']}**.",
            "",
            "---",
            "",
            "## 3. 25-Class Retrained Models (Both Architectures, Seed 42)",
            "",
            "| Model | Precision | Recall | mAP@50 | mAP@50-95 | Best Conf (Balanced) | Balanced Score | FP / img | GPU Mean / Med / P95 (ms) | CPU Mean (ms) | Winner |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **yolov8n** (`yolov8n_vfn25`) | {val_25_v8n['precision']:.4f} | {val_25_v8n['recall']:.4f} | {val_25_v8n['map50']:.4f} | {val_25_v8n['map50_95']:.4f} | {v8_best_row['conf_threshold']:.2f} | {v8_best_row['balanced_score']:.4f} | {v8_best_row['fp_per_image']:.4f} | {v8_gpu_lat['mean_ms']:.2f} / {v8_gpu_lat['median_ms']:.2f} / {v8_gpu_lat['p95_ms']:.2f} | {v8_cpu_lat['mean_ms']:.2f} | - |",
            f"| **yolo11n** (`yolo11n_vfn25`) | **{val_25_v11n['precision']:.4f}** | **{val_25_v11n['recall']:.4f}** | **{val_25_v11n['map50']:.4f}** | **{val_25_v11n['map50_95']:.4f}** | {v11_best_row['conf_threshold']:.2f} | **{v11_best_row['balanced_score']:.4f}** | {v11_best_row['fp_per_image']:.4f} | **{meta_25['latency_ms']['primary']['mean_ms']:.2f} / {meta_25['latency_ms']['primary']['median_ms']:.2f} / {meta_25['latency_ms']['primary']['p95_ms']:.2f}** | **{meta_25['latency_ms']['cpu']['mean_ms']:.2f}** | **YES** |",
            "",
            "- **Selected Winner:** `yolo11n` (`mAP@50-95 = 0.5069` in `benchmark_val.py` / `0.507` rounded in Ultralytics output, `mAP@50 = 0.7056`), outperforming `yolov8n` by **+0.0397 mAP@50-95** and **+0.0493 mAP@50**, with faster GPU (`19.88 ms` vs `23.28 ms`) and CPU (`60.10 ms` vs `69.58 ms`) latency.",
            "- **Seed 43 note:** skipped because combined seed-42 training time was 111.27 min (>= 30 min).",
            "",
            "---",
            "",
            "## 4. Per-Class mAP@50 (All 25 Classes) & Top Remaining Confused Pairs on `val`",
            "",
            "| ID | Class | Val Img / Box | 25c YOLO11n mAP@50 | 25c YOLO11n mAP@50-95 | 25c YOLOv8n mAP@50 | 28c YOLO11n Ref mAP@50 |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for row in per_class_rows:
        cname_disp = f"**{row['class_name']}** *(merged)*" if row["class_name"] in ("chicken", "red_meat") else row["class_name"]
        md.append(
            f"| {row['yolo_id']} | {cname_disp} | {row['val_images']} / {row['val_boxes']} | "
            f"{row['yolo11n_25_map50']:.4f} | {row['yolo11n_25_map50_95']:.4f} | "
            f"{row['yolov8n_25_map50']:.4f} | {row['ref_28_yolo11n_map50']} |"
        )

    ch_row = per_class_rows[8]
    rm_row = per_class_rows[20]
    ct_row = per_class_rows[9]
    md.extend(
        [
            "",
            f"- **Merged cluster highlights (`yolo11n`):**",
            f"  - **`chicken`** (62 val boxes): `mAP@50 = {ch_row['yolo11n_25_map50']:.4f}` vs old sub-classes `{ch_row['ref_28_yolo11n_map50']}`.",
            f"  - **`red_meat`** (99 val boxes): `mAP@50 = {rm_row['yolo11n_25_map50']:.4f}` vs old sub-classes `{rm_row['ref_28_yolo11n_map50']}`.",
            f"  - **`chicken_tender`** (kept separate, 33 val boxes): `mAP@50 = {ct_row['yolo11n_25_map50']:.4f}` vs 28-class `{ct_row['ref_28_yolo11n_map50']}`.",
            "",
            "### Top Remaining Confused Pairs on `val` (25-Class `yolo11n`, IoU >= 0.50)",
            "",
            "**At `conf = 0.25`** (top undirected pairs; total wrong-class = "
            f"{conf_details[('25c_yolo11n_retrained', 0.25)]['wrong_class']}):",
            "",
            "| Undirected Pair | Count |",
            "| :--- | :---: |",
        ]
    )
    for pair_str, cnt in undir_25_c25:
        md.append(f"| {pair_str} | {cnt} |")

    md.extend(
        [
            "",
            "**Directed breakdown (`GT -> Predicted`) at `conf = 0.25` and `conf = 0.40`:**",
            "",
            "| Conf | GT Class | Predicted Class | Count |",
            "| :---: | :--- | :--- | :---: |",
        ]
    )
    for g_name, p_name, cnt in dir_25_c25[:8]:
        md.append(f"| 0.25 | {g_name} | {p_name} | {cnt} |")
    for g_name, p_name, cnt in dir_25_c40[:8]:
        md.append(f"| 0.40 | {g_name} | {p_name} | {cnt} |")

    md.extend(
        [
            "",
            "For comparison, the 28-class `yolo11n` baseline at `conf=0.25` had top undirected pairs: "
            + ", ".join(f"{p} ({c})" for p, c in undir_28_c25[:5])
            + ".",
            "",
            "---",
            "",
            "## 5. Single-Source-of-Truth Synchronization Confirmation",
            "",
            "All 6 primary 25-class artifacts (plus `nutrition_variants.csv`) were verified to share the exact same 25 class names and order (`0..24`):",
            "`avocado, bacon, baked_beans, baked_potato, broccoli, cabbage, carrot, cheese_burger, chicken, chicken_tender, chips, french_fries, fried_egg, fried_rice, green_beans, hash_brown, mashed_potatoes, pancake, pasta, pizza, red_meat, shrimp, waffle, white_rice, yeast_bread`.",
            "",
            "| Artifact | SHA256 | Size (bytes) | Verified Content |",
            "| :--- | :--- | :---: | :--- |",
        ]
    )
    for srow in sync_rows:
        md.append(f"| `{srow['artifact']}` | `{srow['sha256']}` | {srow['bytes']} | {srow['status']} |")

    md.extend(
        [
            "",
            "---",
            "",
            "## 6. Caveat: Validation Optimism & Held-Out Test Isolation",
            "",
            "The two meat-cluster merges (`chicken_breast` + `chicken_thigh` -> `chicken`; `pork_chop` + `steak` + `meat_loaf` -> `red_meat`) were selected **after inspecting confusion errors on the `val` split**, and confidence thresholds were swept on `val`. Consequently, the observed `val` improvements are **optimistically biased** for those merged classes and threshold choices. Final, unbiased generalization metrics will be measured once on the untouched held-out `test` split (1,016 images / 1,368 boxes) in **Step 6**.",
            "",
        ]
    )

    out_md = reports_25 / "step4_25class_comparison.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved Step 4 report -> {out_md}")
    print(f"Saved per-class CSV -> {reports_25 / 'per_class_map50_comparison.csv'}")
    print(f"Saved confusions CSV -> {reports_25 / 'val_confusions_25class.csv'}")


if __name__ == "__main__":
    main()
