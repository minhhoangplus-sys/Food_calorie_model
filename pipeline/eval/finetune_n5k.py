"""Fine-tune the Step 4 YOLO11n on VFN train + Nutrition5k train (OWLv2 auto-boxes) to learn overhead photos.

    python pipeline/eval/finetune_n5k.py [--epochs 30] [--repeat 4]            # 28 classes -> models/best_n5k.pt
    python pipeline/eval/finetune_n5k.py --weights models/best_v1_25class.pt --vfn ../yolo_dataset_25 \
        --n5k data/nutrition5k/yolo25 --out models/best_n5k_25.pt --name n5k_25 --work data/nutrition5k/finetune_25

Never touches VFN test or Nutrition5k test. Saves --out; the start weights are left as is.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
VFN = REPO.parent / "yolo_dataset"
N5K = REPO / "data" / "nutrition5k" / "yolo"
WORK = REPO / "data" / "nutrition5k" / "finetune"


def build_lists(repeat: int, n5k_val: int, seed: int = 42, vfn: Path = VFN, n5k: Path = N5K, work: Path = WORK) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    plates = sorted((n5k / "train" / "images").glob("*.png"))
    random.Random(seed).shuffle(plates)
    hold, fit = plates[:n5k_val], plates[n5k_val:]
    vfn_train = sorted((vfn / "images" / "train").glob("*.jpg"))
    vfn_val = sorted((vfn / "images" / "val").glob("*.jpg"))
    (work / "train.txt").write_text("\n".join(map(str, vfn_train + fit * repeat)) + "\n")
    (work / "val.txt").write_text("\n".join(map(str, vfn_val + hold)) + "\n")
    (work / "n5k_val_ids.txt").write_text("\n".join(p.stem for p in hold) + "\n")
    names = yaml.safe_load((vfn / "data.yaml").read_text())["names"]
    data = {"path": str(work), "train": "train.txt", "val": "val.txt", "nc": len(names), "names": names}
    out = work / "data.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"train: VFN {len(vfn_train)} + N5k {len(fit)} x{repeat}; val: VFN {len(vfn_val)} + N5k {len(hold)}")
    return out


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--repeat", type=int, default=4, help="times each N5k train photo appears per epoch")
    ap.add_argument("--n5k-val", type=int, default=40)
    ap.add_argument("--weights", default="models/best.pt", help="start weights (relative to the repo)")
    ap.add_argument("--vfn", default=str(VFN), help="VFN YOLO dataset folder")
    ap.add_argument("--n5k", default="data/nutrition5k/yolo", help="Nutrition5k YOLO folder (relative to the repo)")
    ap.add_argument("--out", default="models/best_n5k.pt", help="where to save the result (relative to the repo)")
    ap.add_argument("--name", default="n5k", help="run name under runs/finetune/")
    ap.add_argument("--work", default="data/nutrition5k/finetune", help="folder for the image lists (relative to the repo)")
    args = ap.parse_args()
    data = build_lists(args.repeat, args.n5k_val, vfn=Path(args.vfn), n5k=REPO / args.n5k, work=REPO / args.work)
    hp = yaml.safe_load((REPO / "Modeling" / "config.yaml").read_text())["training"]
    model = YOLO(str(REPO / args.weights))
    model.train(
        data=str(data), epochs=args.epochs, patience=10, imgsz=hp["imgsz"], batch=hp["batch"], seed=hp["seed"],
        deterministic=True, workers=hp["workers"], optimizer="AdamW", lr0=hp["lr0"] / 2, cos_lr=True,
        fliplr=hp["fliplr"], scale=hp["scale"], hsv_h=hp["hsv_h"], hsv_s=hp["hsv_s"],
        hsv_v=hp["hsv_v"], project=str(REPO / "runs" / "finetune"), name=args.name, exist_ok=True, verbose=False,
    )
    best = REPO / "runs" / "finetune" / args.name / "weights" / "best.pt"
    shutil.copyfile(best, REPO / args.out)
    print(f"saved {REPO / args.out}")


if __name__ == "__main__":
    main()
