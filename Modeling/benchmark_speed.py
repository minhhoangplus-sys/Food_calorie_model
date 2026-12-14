"""Benchmark built-in PyTorch & TorchScript inference latency and FP16 val accuracy.

Zero external downloads; uses PyTorch and Ultralytics built-in export/half support.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from eval_val_breakdown import VFN_ROOT, _ensure_vfn_val_yaml

REPO_ROOT = _SCRIPT_DIR.parent


def _time_predict(
    model: Any,
    image_paths: list[Path],
    device: str,
    imgsz: int,
    half: bool,
    warmup: int,
    n_images: int,
) -> dict[str, float]:
    import torch

    warm = image_paths[:warmup]
    test = (image_paths[warmup : warmup + n_images] or image_paths)
    if len(test) < n_images:
        test = (image_paths * ((n_images // len(image_paths)) + 1))[:n_images]

    for p in warm:
        model.predict(str(p), imgsz=imgsz, device=device, half=half, verbose=False)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for p in test:
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(str(p), imgsz=imgsz, device=device, half=half, verbose=False)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    p95_idx = min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))
    return {
        "mean_ms": statistics.mean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": times_sorted[p95_idx],
    }


def main() -> None:
    import torch
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    weights = args.weights.resolve()
    val_paths = sorted((VFN_ROOT / "images" / "val").glob("*.jpg"))
    data_yaml = _ensure_vfn_val_yaml()

    pt_model = YOLO(str(weights))
    rows: list[tuple[str, dict[str, float]]] = []

    print("Benchmarking PyTorch GPU FP32...", flush=True)
    rows.append(("PyTorch GPU FP32", _time_predict(pt_model, val_paths, "0", args.imgsz, False, 10, 100)))

    print("Benchmarking PyTorch GPU FP16...", flush=True)
    rows.append(("PyTorch GPU FP16", _time_predict(pt_model, val_paths, "0", args.imgsz, True, 10, 100)))

    print("Verifying FP16 accuracy on VFN val...", flush=True)
    res_fp32 = pt_model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, batch=16, iou=0.70, half=False, verbose=False, plots=False)
    res_fp16 = pt_model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, batch=16, iou=0.70, half=True, verbose=False, plots=False)

    print("Benchmarking PyTorch CPU FP32...", flush=True)
    rows.append(("PyTorch CPU FP32", _time_predict(pt_model, val_paths, "cpu", args.imgsz, False, 5, 20)))

    print("Exporting to TorchScript...", flush=True)
    ts_path = Path(pt_model.export(format="torchscript", imgsz=args.imgsz))
    del pt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ts_model = YOLO(str(ts_path), task="detect")
    try:
        print("Benchmarking TorchScript GPU FP32...", flush=True)
        rows.append(("TorchScript GPU FP32", _time_predict(ts_model, val_paths, "0", args.imgsz, False, 10, 100)))
    except Exception as exc:
        print(f"TorchScript GPU skipped: {exc}", flush=True)

    print("Benchmarking TorchScript CPU FP32...", flush=True)
    rows.append(("TorchScript CPU FP32", _time_predict(ts_model, val_paths, "cpu", args.imgsz, False, 5, 20)))

    lines = [
        f"# Speed & FP16 Accuracy Benchmark — `{weights.parent.parent.name}/{weights.name}` (`imgsz={args.imgsz}`)",
        "",
        "## 1. Single-Image (`batch=1`) Latency",
        "",
        "| Runtime / Precision | Mean (ms) | Median (ms) | P95 (ms) |",
        "|---|---:|---:|---:|",
    ]
    for label, d in rows:
        lines.append(f"| {label} | {d['mean_ms']:.2f} | {d['median_ms']:.2f} | {d['p95_ms']:.2f} |")

    lines.extend(
        [
            "",
            "## 2. FP32 vs FP16 Accuracy Check (VFN `val`, 547 images)",
            "",
            "| Precision | P | R | mAP@50 | mAP@50-95 |",
            "|---|---:|---:|---:|---:|",
            f"| FP32 | {float(res_fp32.box.mp):.4f} | {float(res_fp32.box.mr):.4f} | {float(res_fp32.box.map50):.4f} | {float(res_fp32.box.map):.4f} |",
            f"| FP16 (`half=True`) | {float(res_fp16.box.mp):.4f} | {float(res_fp16.box.mr):.4f} | {float(res_fp16.box.map50):.4f} | {float(res_fp16.box.map):.4f} |",
            "",
            f"- TorchScript exported to `{ts_path}` (`.torchscript` is git-ignored inside `runs/`).",
        ]
    )

    text = "\n".join(lines) + "\n"
    print("\n" + text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
