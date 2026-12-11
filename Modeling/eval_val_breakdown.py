"""Reusable VFN validation breakdown evaluator for YOLO models.

Evaluates a YOLO checkpoint strictly on VFN `val` (547 images) — never VFN `test`.
Computes Ultralytics mAP50 / mAP50-95 plus a batched per-confidence breakdown across
single-item vs multi-item plates, box sizes, wrong-class vs missed errors, and
overlapping different-class prediction pairs for both agnostic_nms=False and True.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
VFN_ROOT = WORKSPACE_ROOT / "yolo_dataset"


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes a (N, 4) and b (M, 4) in xyxy format."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def _ensure_vfn_val_yaml() -> Path:
    """Ensure a resolved data.yaml pointing strictly to VFN val exists under runs/."""
    resolved = REPO_ROOT / "runs" / "resolved_data.yaml"
    if resolved.is_file():
        return resolved
    vfn_yaml = yaml.safe_load((VFN_ROOT / "data.yaml").read_text(encoding="utf-8"))
    vfn_yaml["path"] = str(VFN_ROOT.resolve())
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(yaml.safe_dump(vfn_yaml, sort_keys=False), encoding="utf-8")
    return resolved


def _load_vfn_val_gts(img_dir: Path, lbl_dir: Path) -> list[dict[str, Any]]:
    """Load VFN val image paths and ground-truth boxes."""
    import cv2

    items: list[dict[str, Any]] = []
    for img_p in sorted(img_dir.glob("*.jpg")):
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        gts = []
        if lbl_p.is_file():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                c, xc, yc, bw, bh = map(float, line.split())
                gts.append(
                    (
                        int(c),
                        (xc - bw / 2.0) * w,
                        (yc - bh / 2.0) * h,
                        (xc + bw / 2.0) * w,
                        (yc + bh / 2.0) * h,
                        bw * bh,
                    )
                )
        items.append({"path": img_p, "gts": gts})
    return items


def run_predict_breakdown(
    model: Any,
    val_items: list[dict[str, Any]],
    conf: float,
    iou_nms: float = 0.70,
    imgsz: int = 640,
    batch_size: int = 16,
    agnostic_nms: bool = False,
) -> dict[str, Any]:
    """Run batched prediction on VFN val and compute greedy 1-to-1 IoU>=0.5 breakdown."""
    total_gt = 0
    total_pred = 0
    tp = 0
    wrong_cls = 0
    overlap_diff_cls = 0

    single_tp = single_gt = 0
    multi_tp = multi_gt = 0
    size_tp = {"small": 0, "med": 0, "large": 0}
    size_gt = {"small": 0, "med": 0, "large": 0}

    paths = [it["path"] for it in val_items]
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        batch_items = val_items[start : start + batch_size]
        preds = model.predict(
            batch_paths,
            conf=conf,
            iou=iou_nms,
            imgsz=imgsz,
            agnostic_nms=agnostic_nms,
            verbose=False,
        )
        for item, res in zip(batch_items, preds):
            gts = item["gts"]
            pboxes = (
                res.boxes.xyxy.cpu().numpy()
                if res.boxes is not None and len(res.boxes)
                else np.zeros((0, 4), dtype=np.float32)
            )
            pcls = (
                res.boxes.cls.cpu().numpy().astype(int)
                if res.boxes is not None and len(res.boxes)
                else np.zeros((0,), dtype=int)
            )
            pconf = (
                res.boxes.conf.cpu().numpy()
                if res.boxes is not None and len(res.boxes)
                else np.zeros((0,), dtype=np.float32)
            )
            # Ensure descending confidence order for greedy matching
            if len(pconf) > 1:
                order = np.argsort(-pconf)
                pboxes, pcls, pconf = pboxes[order], pcls[order], pconf[order]

            total_pred += len(pboxes)
            total_gt += len(gts)

            # Count overlapping different-class prediction pairs (IoU >= 0.70)
            if len(pboxes) > 1:
                piou = box_iou_matrix(pboxes, pboxes)
                for a in range(len(pboxes)):
                    for b in range(a + 1, len(pboxes)):
                        if pcls[a] != pcls[b] and piou[a, b] >= 0.70:
                            overlap_diff_cls += 1

            if not gts:
                continue

            gboxes = np.array([[g[1], g[2], g[3], g[4]] for g in gts], dtype=np.float32)
            gcls = [g[0] for g in gts]
            gareas = [g[5] for g in gts]
            is_multi = len(gts) >= 2

            # Greedy 1-to-1 same-class matching at IoU >= 0.50
            ious = box_iou_matrix(gboxes, pboxes)
            matched_gt: set[int] = set()
            matched_pred: set[int] = set()
            if len(pboxes):
                # Sort candidate same-class pairs by descending IoU
                candidates = []
                for gi in range(len(gts)):
                    for pj in range(len(pboxes)):
                        if gcls[gi] == pcls[pj] and ious[gi, pj] >= 0.50:
                            candidates.append((float(ious[gi, pj]), gi, pj))
                candidates.sort(reverse=True)
                for _, gi, pj in candidates:
                    if gi not in matched_gt and pj not in matched_pred:
                        matched_gt.add(gi)
                        matched_pred.add(pj)

            for gi in range(len(gts)):
                sk = "small" if gareas[gi] < 0.05 else ("med" if gareas[gi] < 0.25 else "large")
                size_gt[sk] += 1
                if is_multi:
                    multi_gt += 1
                else:
                    single_gt += 1

                if gi in matched_gt:
                    tp += 1
                    size_tp[sk] += 1
                    if is_multi:
                        multi_tp += 1
                    else:
                        single_tp += 1
                elif len(pboxes) and float(np.max(ious[gi])) >= 0.50:
                    wrong_cls += 1

    precision = tp / total_pred if total_pred else 0.0
    recall = tp / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    missed = total_gt - tp - wrong_cls

    return {
        "conf": conf,
        "agnostic_nms": agnostic_nms,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "total_pred": total_pred,
        "total_gt": total_gt,
        "wrong_cls": wrong_cls,
        "missed": missed,
        "overlap_diff_cls": overlap_diff_cls,
        "single_recall": single_tp / single_gt if single_gt else 0.0,
        "multi_recall": multi_tp / multi_gt if multi_gt else 0.0,
        "small_recall": size_tp["small"] / size_gt["small"] if size_gt["small"] else 0.0,
        "med_recall": size_tp["med"] / size_gt["med"] if size_gt["med"] else 0.0,
        "large_recall": size_tp["large"] / size_gt["large"] if size_gt["large"] else 0.0,
    }


def evaluate_model(
    weights_path: Path,
    out_path: Path | None = None,
    imgsz: int = 640,
    batch_size: int = 16,
    confs: list[float] | None = None,
) -> dict[str, Any]:
    """Run Ultralytics val + custom breakdown on VFN val and optionally write markdown."""
    from ultralytics import YOLO

    confs = confs or [0.15, 0.20, 0.25, 0.30, 0.35]
    data_yaml = _ensure_vfn_val_yaml()
    model = YOLO(str(weights_path))

    map_results: dict[bool, dict[str, float]] = {}
    for agnostic in (False, True):
        res = model.val(
            data=str(data_yaml),
            split="val",
            imgsz=imgsz,
            batch=batch_size,
            iou=0.70,
            agnostic_nms=agnostic,
            verbose=False,
            plots=False,
        )
        map_results[agnostic] = {
            "precision": float(res.box.mp),
            "recall": float(res.box.mr),
            "map50": float(res.box.map50),
            "map50_95": float(res.box.map),
        }

    val_items = _load_vfn_val_gts(VFN_ROOT / "images" / "val", VFN_ROOT / "labels" / "val")
    rows: list[dict[str, Any]] = []
    for agnostic in (False, True):
        for conf in confs:
            rows.append(
                run_predict_breakdown(
                    model,
                    val_items,
                    conf=conf,
                    iou_nms=0.70,
                    imgsz=imgsz,
                    batch_size=batch_size,
                    agnostic_nms=agnostic,
                )
            )

    if out_path is not None:
        lines = [
            f"# VFN Validation Breakdown — `{weights_path.name}`",
            "",
            f"- **Weights:** `{weights_path}`",
            f"- **Split:** VFN `val` ({len(val_items)} images, {rows[0]['total_gt']} GT boxes)",
            f"- **imgsz:** `{imgsz}`, **NMS IoU:** `0.70`",
            "",
            "## 1. Ultralytics `model.val` Summary",
            "",
            "| `agnostic_nms` | Precision | Recall | mAP@50 | mAP@50-95 |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
        for agnostic in (False, True):
            m = map_results[agnostic]
            lines.append(
                f"| `{agnostic}` | {m['precision']:.4f} | {m['recall']:.4f} | "
                f"{m['map50']:.4f} | {m['map50_95']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## 2. Confidence & `agnostic_nms` Breakdown (IoU >= 0.50, greedy 1-to-1)",
                "",
                "| `agnostic_nms` | Conf | P | R | F1 | Single R | Multi R | Small R | Med R | Large R | Wrong Cls | Missed | Overlap Diff-Cls |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['agnostic_nms']}` | {r['conf']:.2f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                f"{r['f1']:.3f} | {r['single_recall']:.3f} | {r['multi_recall']:.3f} | "
                f"{r['small_recall']:.3f} | {r['med_recall']:.3f} | {r['large_recall']:.3f} | "
                f"{r['wrong_cls']} | {r['missed']} | {r['overlap_diff_cls']} |"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"map": map_results, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate YOLO weights strictly on VFN val.")
    ap.add_argument("--weights", type=Path, required=True, help="Path to .pt weights")
    ap.add_argument("--out", type=Path, default=None, help="Optional markdown report path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    res = evaluate_model(args.weights, args.out, imgsz=args.imgsz, batch_size=args.batch)
    for agnostic, m in res["map"].items():
        print(
            f"agnostic_nms={str(agnostic):5s} | P={m['precision']:.4f} R={m['recall']:.4f} "
            f"mAP50={m['map50']:.4f} mAP50-95={m['map50_95']:.4f}"
        )


if __name__ == "__main__":
    main()
