"""End-to-end latency of the full app (YOLO + MobileSAM + Depth Anything + mass), per stage.

    CUDA_VISIBLE_DEVICES="" python pipeline/eval/benchmark_latency.py [--config ...] [--n 20] [--warmup 2]   # CPU
    python pipeline/eval/benchmark_latency.py ...                                                           # GPU

Uses Nutrition5k TRAIN images only (never test). Reads the `timings_ms` that predict() returns.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

REPO = Path(__file__).resolve().parents[2]
STAGES = ["yolo_ms", "sam_ms", "depth_ms", "volume_ms", "total_ms"]


def timing_stats(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k in STAGES:
        v = np.array([r[k] for r in rows if k in r], float)
        if len(v):
            out[k] = {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
    return out


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    import torch

    from config_utils import DEFAULT_CONFIG
    from predict import MealPredictor

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default=None, help="write the stats as JSON here")
    a = ap.parse_args()
    sel = [r for r in csv.DictReader((REPO / "data" / "nutrition5k" / "selected.csv").open()) if r["split"] == "train"]
    imgs = [REPO / "data" / "nutrition5k" / "dishes" / r["dish_id"] / "rgb.png" for r in sel[: a.n]]
    mp = MealPredictor(a.config)
    for p in imgs[: a.warmup]:
        mp.predict(p)
    rows = []
    for p in imgs:
        rows.append(mp.predict(p)["timings_ms"])
    stats = timing_stats(rows)
    info = {"device": "cuda" if torch.cuda.is_available() else "cpu", "cpu": cpu_name(), "torch_threads": torch.get_num_threads(),
            "n_images": len(imgs), "warmup": a.warmup, "config": str(a.config), "stats_ms": stats}
    print(json.dumps(info, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
