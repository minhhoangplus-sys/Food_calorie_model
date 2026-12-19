"""Score detectors on the SAME 536 VFN val images (11 val/test duplicates dropped), 28- and 25-class models.

    python pipeline/eval/eval_vfn_val_536.py

28-class models use the original 28-class labels of those 536 images (image list file); 25-class models use
../yolo_dataset_25. Only VFN val is read; VFN test is never touched. Writes reports/phase1_vfn_val536.md.
Note: 25-class mAP is not comparable with 28-class mAP (merged look-alike classes are easier).
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from build_dataset_25 import VFN_DST, VFN_SRC, val_list_28c  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / "data" / "nutrition5k" / "finetune_25"
MODELS = [  # (weights, classes)
    ("best.pt", 28), ("best_n5k.pt", 28), ("best_v1_25class.pt", 25), ("best_n5k_25.pt", 25),
]


def yaml_for(classes: int) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    if classes == 25:
        return VFN_DST / "data.yaml"
    names = yaml.safe_load((VFN_SRC / "data.yaml").read_text())["names"]
    lst = WORK / "vfn_val536_28c.txt"
    lst.write_text("\n".join(map(str, val_list_28c())) + "\n")
    out = WORK / "vfn_val536_28c.yaml"
    out.write_text(yaml.safe_dump({"path": str(WORK), "train": lst.name, "val": lst.name, "nc": len(names), "names": names}, sort_keys=False))
    return out


def main() -> None:
    from ultralytics import YOLO

    L = ["# VFN val, 536 images / 734 boxes (11 val images that duplicate test images are dropped)", "",
         "| Model | Classes | Boxes scored | mAP50-95 | mAP50 | Precision | Recall |", "|---|---|---|---|---|---|---|"]
    for wname, nc in MODELS:
        data = yaml_for(nc)
        if nc == 25:
            data25 = yaml.safe_load(data.read_text())
            data25["path"] = str(VFN_DST)  # data.yaml has `path: .`
            data = WORK / "vfn_val536_25c.yaml"
            data.write_text(yaml.safe_dump(data25, sort_keys=False))
        m = YOLO(str(REPO / "models" / wname)).val(
            data=str(data), split="val", imgsz=640, batch=16, verbose=False, plots=False,
            project=str(REPO / "runs" / "finetune"), name=f"val536_{wname}", exist_ok=True)
        b = m.box
        n_box = int(m.nt_per_class.sum()) if hasattr(m, "nt_per_class") else -1
        L.append(f"| {wname} | {nc} | {n_box} | {b.map:.4f} | {b.map50:.4f} | {b.mp:.4f} | {b.mr:.4f} |")
        print(L[-1], flush=True)
    L += ["", "28-class and 25-class mAP are not apples-to-apples: the 25-class model merges look-alike meats, which are the hardest classes."]
    out = REPO / "reports" / "phase1_vfn_val536.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
