"""Detection before/after fine-tuning: models/best.pt vs models/best_n5k.pt.

    python pipeline/eval/eval_n5k_detection.py           # needs reviewed test labels (n5k_apply_review.py)
    python pipeline/eval/eval_n5k_detection.py --draft   # preview on unreviewed OWLv2 drafts (NOT for the report)

Scores VFN val (no regression check) and Nutrition5k test. Never touches VFN test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
N5K = REPO / "data" / "nutrition5k" / "yolo"


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--classes", type=int, choices=[28, 25], default=28,
                    help="28: best.pt vs best_n5k.pt (default, as before); 25: best_v1_25class.pt vs best_n5k_25.pt")
    ap.add_argument("--out", default=None, help="report path (default depends on --classes)")
    args = ap.parse_args()
    if args.classes == 25:
        n5k, vfn_root, weights, default_out = REPO / "data" / "nutrition5k" / "yolo25", REPO.parent / "yolo_dataset_25", (
            "best_v1_25class.pt", "best_n5k_25.pt"), "step5_n5k_detection_25.md"
    else:
        n5k, vfn_root, weights, default_out = N5K, REPO.parent / "yolo_dataset", ("best.pt", "best_n5k.pt"), (
            "step5_n5k_detection_DRAFT.md" if args.draft else "step5_n5k_detection.md")
    if not args.draft and not (n5k / "test" / "REVIEWED").exists():
        sys.exit("Test boxes are not reviewed yet. Run n5k_apply_review.py first, or use --draft for a preview.")
    names = yaml.safe_load((vfn_root / "data.yaml").read_text())["names"]
    n5k_yaml = n5k / "test_eval.yaml"
    n5k_yaml.write_text(yaml.safe_dump({"path": str(n5k), "train": "train/images", "val": "test/images", "nc": len(names), "names": names}))
    vfn = yaml.safe_load((vfn_root / "data.yaml").read_text())
    vfn["path"] = str(vfn_root)  # the original uses "." (relative to wherever you run it)
    vfn_yaml = n5k / "vfn_val_eval.yaml"
    vfn_yaml.write_text(yaml.safe_dump(vfn))
    sets = {"VFN val": str(vfn_yaml), "Nutrition5k test": str(n5k_yaml)}
    tag = "DRAFT labels (unreviewed) — preview only" if args.draft else "team-reviewed labels"
    L = ["# Detection: before vs after Nutrition5k fine-tuning", "", f"Nutrition5k test boxes: {tag}.", "",
         "| Model | Data | mAP50-95 | mAP50 | Precision | Recall |", "|---|---|---|---|---|---|"]
    for wname in weights:
        model = YOLO(str(REPO / "models" / wname))
        for sname, data in sets.items():
            m = model.val(data=data, split="val", imgsz=640, batch=16, verbose=False, plots=False,
                          project=str(REPO / "runs" / "finetune"), name=f"val_{wname}_{sname}".replace(" ", "_"), exist_ok=True)
            b = m.box
            L.append(f"| {wname} | {sname} | {b.map:.4f} | {b.map50:.4f} | {b.mp:.4f} | {b.mr:.4f} |")
    out = Path(args.out) if args.out else REPO / "reports" / default_out
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
