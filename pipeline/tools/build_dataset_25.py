"""Build the 25-class datasets from the frozen 28-class ones (labels remapped, images hard-linked).

    python pipeline/tools/build_dataset_25.py            # -> ../yolo_dataset_25/ and data/nutrition5k/yolo25/

Never modifies the sources. VFN test labels are remapped (so the folder is complete) but nothing here scores them.
The 11 val images that duplicate test images (found by the teammate's leak check) are dropped from val.
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import yaml

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from remap_25 import DEFAULT_MAPPING_CSV, Mapping, load_mapping, remap_label_text  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
VFN_SRC = REPO.parent / "yolo_dataset"
VFN_DST = REPO.parent / "yolo_dataset_25"
N5K_SRC = REPO / "data" / "nutrition5k" / "yolo"
N5K_DST = REPO / "data" / "nutrition5k" / "yolo25"

# val images that are duplicates of test images (teammate's data_pipeline/duplicate_report.csv, val-test rows)
DROP_VAL = {f"{i}.jpg" for i in (
    "734658", "744173", "825814", "826320", "826344", "826939", "826979", "828469", "828507", "828509", "829331")}


def link_file(src: Path, dst: Path) -> None:
    """Hard link (no extra disk); symlink if the filesystems differ. Existing target is replaced."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        os.symlink(src.resolve(), dst)


def remap_split(src: Path, dst: Path, split: str, m: Mapping, drop: set[str] = frozenset(), img_ext: str | None = None,
                split_first: bool = False) -> dict:
    """images/<split> + labels/<split> (or <split>/images + <split>/labels) -> same layout under dst, 25-class ids."""
    def at(root: Path, kind: str) -> Path:
        return root / split / kind if split_first else root / kind / split

    img_dir, lab_dir = at(src, "images"), at(src, "labels")
    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and (img_ext is None or p.suffix == img_ext))
    n_img = n_box = 0
    class_images: Counter = Counter()
    class_boxes: Counter = Counter()
    at(dst, "labels").mkdir(parents=True, exist_ok=True)
    for img in imgs:
        if img.name in drop:
            continue
        link_file(img, at(dst, "images") / img.name)
        lab = lab_dir / f"{img.stem}.txt"
        out = remap_label_text(lab.read_text(), m) if lab.exists() else ""
        (at(dst, "labels") / f"{img.stem}.txt").write_text(out)
        ids = [int(line.split()[0]) for line in out.splitlines()]
        n_img += 1
        n_box += len(ids)
        class_boxes.update(ids)
        class_images.update(set(ids))
    return {"images": n_img, "boxes": n_box, "class_images": class_images, "class_boxes": class_boxes}


def val_list_28c(vfn_src: Path = VFN_SRC, drop: set[str] = DROP_VAL) -> list[Path]:
    """The 28-class val images that remain after the 11 duplicates are dropped (same 536 images as the 25-class val)."""
    return sorted(p for p in (vfn_src / "images" / "val").glob("*.jpg") if p.name not in drop)


def write_vfn_yaml(dst: Path, m: Mapping) -> None:
    data = {"path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
            "nc": len(m.new_names), "names": {i: n for i, n in enumerate(m.new_names)}}
    (dst / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def main() -> None:
    m = load_mapping(DEFAULT_MAPPING_CSV)
    print("== VFN -> yolo_dataset_25")
    for split in ("train", "val", "test"):
        s = remap_split(VFN_SRC, VFN_DST, split, m, drop=DROP_VAL if split == "val" else frozenset())
        print(f"{split}: {s['images']} images, {s['boxes']} boxes")
    write_vfn_yaml(VFN_DST, m)
    print("== Nutrition5k -> yolo25")
    for split in ("train", "test"):
        s = remap_split(N5K_SRC, N5K_DST, split, m, img_ext=".png", split_first=True)
        print(f"{split}: {s['images']} images, {s['boxes']} boxes")
    if (N5K_SRC / "test" / "REVIEWED").exists():
        (N5K_DST / "test" / "REVIEWED").write_text("team-reviewed boxes, remapped to 25 classes\n")
    names = {i: n for i, n in enumerate(m.new_names)}
    (N5K_DST / "test_eval.yaml").write_text(yaml.safe_dump(
        {"path": str(N5K_DST), "train": "train/images", "val": "test/images", "nc": 25, "names": names}, sort_keys=False))
    (N5K_DST / "vfn_val_eval.yaml").write_text(yaml.safe_dump(
        {"path": str(VFN_DST), "train": "images/train", "val": "images/val", "test": "images/test", "nc": 25, "names": names}, sort_keys=False))
    print(f"wrote {N5K_DST / 'test_eval.yaml'} and vfn_val_eval.yaml")


if __name__ == "__main__":
    main()
