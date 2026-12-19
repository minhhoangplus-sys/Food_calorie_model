"""Rebuild the Nutrition5k YOLO image folders from the downloaded dishes (no labelling, no model).

    python pipeline/tools/n5k_download.py        # 1. fetch the 319 plates (~173 MB) from Google's public bucket
    python pipeline/tools/n5k_build_images.py    # 2. copy each labelled plate's rgb.png into yolo/{train,test}/images

The box labels in data/nutrition5k/yolo/{train,test}/labels come from git (train: OWLv2 auto-boxes,
test: team hand-corrected). This script never writes labels, so they stay exactly as committed.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

N5K = Path(__file__).resolve().parents[2] / "data" / "nutrition5k"


def build_images(root: Path = N5K) -> tuple[int, list[str]]:
    """Copy dishes/<id>/rgb.png -> yolo/<split>/images/<id>.png for every label file. Returns (copied, missing ids)."""
    copied, missing = 0, []
    for split in ("train", "test"):
        labels = sorted((root / "yolo" / split / "labels").glob("*.txt"))
        out = root / "yolo" / split / "images"
        out.mkdir(parents=True, exist_ok=True)
        for lab in labels:
            src = root / "dishes" / lab.stem / "rgb.png"
            dst = out / f"{lab.stem}.png"
            if dst.exists():
                continue
            if not src.exists():
                missing.append(lab.stem)
                continue
            shutil.copyfile(src, dst)
            copied += 1
    return copied, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=N5K)
    a = ap.parse_args()
    copied, missing = build_images(a.root)
    print(f"copied {copied} images; missing dishes: {len(missing)}")
    if missing:
        print("run pipeline/tools/n5k_download.py first; missing e.g.", missing[:5])


if __name__ == "__main__":
    main()
