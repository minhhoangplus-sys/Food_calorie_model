"""Merge 2 meat clusters (28 -> 25 classes) from the frozen yolo_dataset/.

Creates:
  - data_pipeline/class_mapping_25.csv
  - yolo_dataset_25/ (images copied, labels remapped, data.yaml without `path`)
  - data_pipeline/dataset_stats_25.csv
  - data_pipeline/visual_check_25.png (20 random train/val samples)

Never modifies yolo_dataset/ or data_pipeline/class_mapping.csv.
"""

from __future__ import annotations

import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DATASET = REPO_ROOT / "yolo_dataset"
DST_DATASET = REPO_ROOT / "yolo_dataset_25"
SRC_MAPPING_CSV = REPO_ROOT / "data_pipeline" / "class_mapping.csv"
SRC_STATS_CSV = REPO_ROOT / "data_pipeline" / "dataset_stats.csv"

OUT_MAPPING_CSV = REPO_ROOT / "data_pipeline" / "class_mapping_25.csv"
OUT_STATS_CSV = REPO_ROOT / "data_pipeline" / "dataset_stats_25.csv"
OUT_VISUAL_PNG = REPO_ROOT / "data_pipeline" / "visual_check_25.png"

SPLITS = ("train", "val", "test")
EXPECTED_IMAGES = {"train": 3576, "val": 536, "test": 1016}
EXPECTED_BOXES = {"train": 4743, "val": 734, "test": 1368}

MERGE_MAP = {
    "chicken_breast": "chicken",
    "chicken_thigh": "chicken",
    "pork_chop": "red_meat",
    "steak": "red_meat",
    "meat_loaf": "red_meat",
}

EXPECTED_NEW_NAMES = [
    "avocado",
    "bacon",
    "baked_beans",
    "baked_potato",
    "broccoli",
    "cabbage",
    "carrot",
    "cheese_burger",
    "chicken",
    "chicken_tender",
    "chips",
    "french_fries",
    "fried_egg",
    "fried_rice",
    "green_beans",
    "hash_brown",
    "mashed_potatoes",
    "pancake",
    "pasta",
    "pizza",
    "red_meat",
    "shrimp",
    "waffle",
    "white_rice",
    "yeast_bread",
]


def load_and_validate_old_mapping() -> tuple[dict[int, str], dict[int, int]]:
    """Load class_mapping.csv and verify 100% agreement with yolo_dataset/data.yaml."""
    with (SRC_DATASET / "data.yaml").open("r", encoding="utf-8") as f:
        src_yaml = yaml.safe_load(f)

    yaml_names = {int(k): str(v) for k, v in src_yaml["names"].items()}
    assert int(src_yaml["nc"]) == 28, f"Expected nc=28, got {src_yaml['nc']}"
    assert list(range(28)) == sorted(yaml_names.keys()), "YAML class ids must be 0..27"

    df_map = pd.read_csv(SRC_MAPPING_CSV)
    assert len(df_map) == 28, f"Expected 28 rows in {SRC_MAPPING_CSV}, got {len(df_map)}"

    old_id_to_name: dict[int, str] = {}
    old_id_to_vfn: dict[int, int] = {}
    for _, row in df_map.iterrows():
        yid = int(row["yolo_id"])
        cname = str(row["class_name"])
        vid = int(row["vfn_id"])
        assert yaml_names[yid] == cname, f"Mismatch at id={yid}: yaml={yaml_names[yid]} csv={cname}"
        old_id_to_name[yid] = cname
        old_id_to_vfn[yid] = vid

    return old_id_to_name, old_id_to_vfn


def build_new_mapping(
    old_id_to_name: dict[int, str],
    old_id_to_vfn: dict[int, int],
) -> tuple[dict[int, int], dict[int, str], list[dict[str, object]]]:
    """Build alphabetical 25-class mapping and write data_pipeline/class_mapping_25.csv."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for old_id in sorted(old_id_to_name):
        old_name = old_id_to_name[old_id]
        new_name = MERGE_MAP.get(old_name, old_name)
        grouped[new_name].append(old_id)

    new_names = sorted(grouped.keys())
    assert len(new_names) == 25, f"Expected 25 classes, got {len(new_names)}"
    assert new_names == EXPECTED_NEW_NAMES, f"Unexpected class list: {new_names}"

    old_to_new: dict[int, int] = {}
    new_id_to_name: dict[int, str] = {}
    mapping_rows: list[dict[str, object]] = []

    for new_id, new_name in enumerate(new_names):
        old_ids = sorted(grouped[new_name])
        for oid in old_ids:
            old_to_new[oid] = new_id
        new_id_to_name[new_id] = new_name
        mapping_rows.append(
            {
                "new_id": new_id,
                "class_name": new_name,
                "old_yolo_ids": ";".join(str(x) for x in old_ids),
                "old_class_names": ";".join(old_id_to_name[x] for x in old_ids),
                "vfn_ids": ";".join(str(old_id_to_vfn[x]) for x in old_ids),
                "is_merged": len(old_ids) > 1,
            }
        )

    with OUT_MAPPING_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "new_id",
                "class_name",
                "old_yolo_ids",
                "old_class_names",
                "vfn_ids",
                "is_merged",
            ],
        )
        writer.writeheader()
        writer.writerows(mapping_rows)

    return old_to_new, new_id_to_name, mapping_rows


def copy_and_remap_dataset(
    old_to_new: dict[int, int],
    new_id_to_name: dict[int, str],
) -> dict[str, dict[str, list[tuple[int, int, str, str, str, str]]]]:
    """Copy images and remap labels into yolo_dataset_25/. Returns source box records per split."""
    src_records: dict[str, dict[str, list[tuple[int, int, str, str, str, str]]]] = {}

    for split in SPLITS:
        src_img_dir = SRC_DATASET / "images" / split
        src_lbl_dir = SRC_DATASET / "labels" / split
        dst_img_dir = DST_DATASET / "images" / split
        dst_lbl_dir = DST_DATASET / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(p for p in src_img_dir.iterdir() if p.is_file())
        for img_path in img_files:
            dst_img = dst_img_dir / img_path.name
            if dst_img.is_symlink():
                dst_img.unlink()
            if not (dst_img.is_file() and dst_img.stat().st_size == img_path.stat().st_size):
                shutil.copy2(img_path, dst_img)

        split_records: dict[str, list[tuple[int, int, str, str, str, str]]] = {}
        lbl_files = sorted(p for p in src_lbl_dir.iterdir() if p.is_file() and p.suffix == ".txt")
        for lbl_path in lbl_files:
            out_lines: list[str] = []
            img_boxes: list[tuple[int, int, str, str, str, str]] = []
            for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                assert len(parts) == 5, f"Unexpected label format in {lbl_path}: {raw_line!r}"
                old_id = int(parts[0])
                assert 0 <= old_id <= 27, f"Old class id out of range in {lbl_path}: {old_id}"
                new_id = old_to_new[old_id]
                xc, yc, bw, bh = parts[1], parts[2], parts[3], parts[4]
                out_lines.append(f"{new_id} {xc} {yc} {bw} {bh}")
                img_boxes.append((old_id, new_id, xc, yc, bw, bh))

            dst_lbl = dst_lbl_dir / lbl_path.name
            dst_lbl.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
            split_records[lbl_path.stem] = img_boxes

        src_records[split] = split_records

    data_yaml = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 25,
        "names": {int(k): v for k, v in new_id_to_name.items()},
    }
    with (DST_DATASET / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    return src_records


def _compute_iou_xywh(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two normalized (xc, yc, w, h) boxes."""
    ax1, ay1 = box_a[0] - box_a[2] / 2.0, box_a[1] - box_a[3] / 2.0
    ax2, ay2 = box_a[0] + box_a[2] / 2.0, box_a[1] + box_a[3] / 2.0
    bx1, by1 = box_b[0] - box_b[2] / 2.0, box_b[1] - box_b[3] / 2.0
    bx2, by2 = box_b[0] + box_b[2] / 2.0, box_b[1] + box_b[3] / 2.0

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def verify_and_collect_stats(
    old_id_to_name: dict[int, str],
    old_to_new: dict[int, int],
    new_id_to_name: dict[int, str],
    src_records: dict[str, dict[str, list[tuple[int, int, str, str, str, str]]]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Re-read yolo_dataset_25/ from disk, run all assertions, find IoU>=0.8 pairs, and build stats."""
    # Check no symlinks anywhere in DST_DATASET
    symlinks = [p for p in DST_DATASET.rglob("*") if p.is_symlink()]
    assert not symlinks, f"Found symlinks in {DST_DATASET}: {symlinks[:5]}"

    # Verify data.yaml
    with (DST_DATASET / "data.yaml").open("r", encoding="utf-8") as f:
        dst_yaml = yaml.safe_load(f)
    assert "path" not in dst_yaml, "yolo_dataset_25/data.yaml must NOT have a 'path' key"
    assert dst_yaml["nc"] == 25
    assert {int(k): v for k, v in dst_yaml["names"].items()} == new_id_to_name

    stats_rows: list[dict[str, object]] = []
    high_iou_pairs: list[dict[str, object]] = []

    print("\n=== Automated Verification & Per-Class Counts ===")
    for split in SPLITS:
        src_imgs = sorted(p.name for p in (SRC_DATASET / "images" / split).iterdir() if p.is_file())
        dst_imgs = sorted(p.name for p in (DST_DATASET / "images" / split).iterdir() if p.is_file())
        assert src_imgs == dst_imgs, f"Image filename mismatch in {split}"
        assert len(dst_imgs) == EXPECTED_IMAGES[split], (
            f"Expected {EXPECTED_IMAGES[split]} images in {split}, got {len(dst_imgs)}"
        )

        src_lbls = sorted(p.name for p in (SRC_DATASET / "labels" / split).iterdir() if p.is_file() and p.suffix == ".txt")
        dst_lbls = sorted(p.name for p in (DST_DATASET / "labels" / split).iterdir() if p.is_file() and p.suffix == ".txt")
        assert src_lbls == dst_lbls, f"Label filename mismatch in {split}"

        old_box_counts: Counter[int] = Counter()
        old_img_counts: Counter[int] = Counter()
        new_box_counts: Counter[int] = Counter()
        new_img_counts: Counter[int] = Counter()

        boxes_1 = boxes_2 = boxes_3 = boxes_ge4 = 0
        multi_class_images = 0
        same_class_x2plus_images = 0
        total_boxes = 0

        for lbl_name in dst_lbls:
            stem = Path(lbl_name).stem
            dst_lbl_path = DST_DATASET / "labels" / split / lbl_name
            lines = [ln.strip() for ln in dst_lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

            # Cross-check with source records
            old_boxes = src_records[split][stem]
            assert len(lines) == len(old_boxes), f"Box count mismatch in {split}/{lbl_name}"

            img_new_classes: list[int] = []
            img_old_classes: list[int] = []
            parsed_boxes: list[tuple[int, tuple[float, float, float, float], int]] = []

            for idx, ln in enumerate(lines):
                parts = ln.split()
                assert len(parts) == 5
                new_id = int(parts[0])
                assert 0 <= new_id <= 24, f"Remapped class id out of range in {split}/{lbl_name}: {new_id}"
                xc, yc, bw, bh = map(float, parts[1:5])
                old_id = old_boxes[idx][0]
                assert old_to_new[old_id] == new_id, f"Remap mismatch in {split}/{lbl_name}"

                img_new_classes.append(new_id)
                img_old_classes.append(old_id)
                new_box_counts[new_id] += 1
                old_box_counts[old_id] += 1
                total_boxes += 1
                parsed_boxes.append((new_id, (xc, yc, bw, bh), old_id))

            for c in set(img_new_classes):
                new_img_counts[c] += 1
            for c in set(img_old_classes):
                old_img_counts[c] += 1

            n_b = len(img_new_classes)
            n_dist = len(set(img_new_classes))
            if n_b == 1:
                boxes_1 += 1
            elif n_b == 2:
                boxes_2 += 1
            elif n_b == 3:
                boxes_3 += 1
            elif n_b >= 4:
                boxes_ge4 += 1

            if n_b >= 2:
                if n_dist >= 2:
                    multi_class_images += 1
                else:
                    same_class_x2plus_images += 1

            # Check pairwise IoU >= 0.8 among same-class boxes in this image
            for i in range(len(parsed_boxes)):
                cls_i, box_i, old_i = parsed_boxes[i]
                for j in range(i + 1, len(parsed_boxes)):
                    cls_j, box_j, old_j = parsed_boxes[j]
                    if cls_i != cls_j:
                        continue
                    iou = _compute_iou_xywh(box_i, box_j)
                    if iou >= 0.8:
                        high_iou_pairs.append(
                            {
                                "split": split,
                                "image": f"{stem}.jpg",
                                "new_id": cls_i,
                                "class_name": new_id_to_name[cls_i],
                                "box_idx_a": i,
                                "box_idx_b": j,
                                "iou": round(iou, 4),
                                "old_class_a": old_id_to_name[old_i],
                                "old_class_b": old_id_to_name[old_j],
                                "created_by_merge": old_i != old_j,
                            }
                        )

        assert total_boxes == EXPECTED_BOXES[split], (
            f"Expected {EXPECTED_BOXES[split]} boxes in {split}, got {total_boxes}"
        )
        assert boxes_1 + boxes_2 + boxes_3 + boxes_ge4 == len(dst_imgs)
        assert multi_class_images + same_class_x2plus_images == boxes_2 + boxes_3 + boxes_ge4

        # Verify merged sums and unmerged identity
        name_to_old_id = {v: k for k, v in old_id_to_name.items()}
        name_to_new_id = {v: k for k, v in new_id_to_name.items()}
        assert new_box_counts[name_to_new_id["chicken"]] == (
            old_box_counts[name_to_old_id["chicken_breast"]]
            + old_box_counts[name_to_old_id["chicken_thigh"]]
        )
        assert new_box_counts[name_to_new_id["red_meat"]] == (
            old_box_counts[name_to_old_id["meat_loaf"]]
            + old_box_counts[name_to_old_id["pork_chop"]]
            + old_box_counts[name_to_old_id["steak"]]
        )
        for new_id, new_name in new_id_to_name.items():
            if new_name not in ("chicken", "red_meat"):
                old_id = name_to_old_id[new_name]
                assert new_box_counts[new_id] == old_box_counts[old_id]
                assert new_img_counts[new_id] == old_img_counts[old_id]

        print(
            f"[{split}] images={len(dst_imgs)} boxes={total_boxes} "
            f"(1={boxes_1}, 2={boxes_2}, 3={boxes_3}, >=4={boxes_ge4}) | "
            f"multi_class={multi_class_images} | same_class_x2+={same_class_x2plus_images} | PASS"
        )
        print(
            f"   chicken={new_box_counts[name_to_new_id['chicken']]} boxes "
            f"(breast={old_box_counts[name_to_old_id['chicken_breast']]} + "
            f"thigh={old_box_counts[name_to_old_id['chicken_thigh']]})"
        )
        print(
            f"   red_meat={new_box_counts[name_to_new_id['red_meat']]} boxes "
            f"(meat_loaf={old_box_counts[name_to_old_id['meat_loaf']]} + "
            f"pork_chop={old_box_counts[name_to_old_id['pork_chop']]} + "
            f"steak={old_box_counts[name_to_old_id['steak']]})"
        )

        stats_rows.append(
            {
                "section": "split_summary",
                "split": split,
                "yolo_id": -1,
                "class_name": "ALL",
                "images": len(dst_imgs),
                "boxes": total_boxes,
                "boxes_1": float(boxes_1),
                "boxes_2": float(boxes_2),
                "boxes_3": float(boxes_3),
                "boxes_ge4": float(boxes_ge4),
                "multi_class_images": float(multi_class_images),
                "same_class_x2plus_images": float(same_class_x2plus_images),
            }
        )
        for new_id in range(25):
            stats_rows.append(
                {
                    "section": "class_breakdown",
                    "split": split,
                    "yolo_id": new_id,
                    "class_name": new_id_to_name[new_id],
                    "images": new_img_counts[new_id],
                    "boxes": new_box_counts[new_id],
                    "boxes_1": "",
                    "boxes_2": "",
                    "boxes_3": "",
                    "boxes_ge4": "",
                    "multi_class_images": "",
                    "same_class_x2plus_images": "",
                }
            )

    pd.DataFrame(stats_rows).to_csv(OUT_STATS_CSV, index=False)
    return stats_rows, high_iou_pairs


def print_per_class_and_comparison_tables(
    stats_rows: list[dict[str, object]],
    high_iou_pairs: list[dict[str, object]],
) -> None:
    """Print per-class counts, old vs new multi_class counts, and IoU>=0.8 pairs."""
    df_new = pd.DataFrame(stats_rows)
    df_cb = df_new[df_new["section"] == "class_breakdown"]

    print("\n=== Per-Class Image & Box Counts (25 classes) ===")
    print(f"{'ID':>2} {'Class':<18} | {'Train (img/box)':>15} | {'Val (img/box)':>13} | {'Test (img/box)':>14}")
    print("-" * 74)
    for cid in range(25):
        sub = df_cb[df_cb["yolo_id"] == cid].set_index("split")
        cname = sub.loc["train", "class_name"]
        tr_s = f"{int(sub.loc['train', 'images'])}/{int(sub.loc['train', 'boxes'])}"
        va_s = f"{int(sub.loc['val', 'images'])}/{int(sub.loc['val', 'boxes'])}"
        te_s = f"{int(sub.loc['test', 'images'])}/{int(sub.loc['test', 'boxes'])}"
        tag = " *" if cname in ("chicken", "red_meat") else ""
        print(f"{cid:>2} {cname + tag:<18} | {tr_s:>15} | {va_s:>13} | {te_s:>14}")

    df_old = pd.read_csv(SRC_STATS_CSV)
    old_sum = df_old[df_old["section"] == "split_summary"].set_index("split")
    new_sum = df_new[df_new["section"] == "split_summary"].set_index("split")

    print("\n=== Old (28-class) vs New (25-class) Multi-Item Counts ===")
    print(f"{'Split':<6} | {'Old multi_cls':>13} {'New multi_cls':>13} {'Delta':>7} | {'Old same_x2+':>12} {'New same_x2+':>12} {'Delta':>7}")
    print("-" * 82)
    for split in SPLITS:
        omc = int(old_sum.loc[split, "multi_class_images"])
        nmc = int(new_sum.loc[split, "multi_class_images"])
        osc = int(old_sum.loc[split, "same_class_x2plus_images"])
        nsc = int(new_sum.loc[split, "same_class_x2plus_images"])
        print(f"{split:<6} | {omc:>13} {nmc:>13} {nmc - omc:>+7} | {osc:>12} {nsc:>12} {nsc - osc:>+7}")

    print(f"\n=== Post-Merge Same-Class High-Overlap Pairs (IoU >= 0.80): {len(high_iou_pairs)} found ===")
    if high_iou_pairs:
        for p in high_iou_pairs:
            print(
                f"  [{p['split']}] {p['image']} | cls={p['new_id']}:{p['class_name']} | "
                f"boxes=({p['box_idx_a']},{p['box_idx_b']}) | IoU={p['iou']:.4f} | "
                f"old=({p['old_class_a']} vs {p['old_class_b']}) | from_merge={p['created_by_merge']}"
            )


def draw_visual_check(new_id_to_name: dict[int, str], seed: int = 42) -> None:
    """Draw 20 random remapped samples from train+val ONLY to data_pipeline/visual_check_25.png."""
    rng = random.Random(seed)
    merged_ids = {k for k, v in new_id_to_name.items() if v in ("chicken", "red_meat")}

    all_tv: list[tuple[str, Path, Path, list[tuple[int, float, float, float, float]]]] = []
    merged_tv: list[tuple[str, Path, Path, list[tuple[int, float, float, float, float]]]] = []

    for split in ("train", "val"):
        img_dir = DST_DATASET / "images" / split
        lbl_dir = DST_DATASET / "labels" / split
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file():
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes: list[tuple[int, float, float, float, float]] = []
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                boxes.append((int(parts[0]), *map(float, parts[1:5])))
            item = (split, img_path, lbl_path, boxes)
            all_tv.append(item)
            if any(b[0] in merged_ids for b in boxes):
                merged_tv.append(item)

    sampled = rng.sample(all_tv, 20)
    n_merged_in_sample = sum(1 for item in sampled if any(b[0] in merged_ids for b in item[3]))
    sampling_rule = f"pure random sample from train+val (seed={seed})"
    if n_merged_in_sample < 4:
        rng2 = random.Random(seed)
        m_part = rng2.sample(merged_tv, 10)
        m_keys = {(it[0], it[1].name) for it in m_part}
        rem_tv = [it for it in all_tv if (it[0], it[1].name) not in m_keys]
        r_part = rng2.sample(rem_tv, 10)
        sampled = m_part + r_part
        rng2.shuffle(sampled)
        sampling_rule = f"stratified random (10 merged-class + 10 other from train+val, seed={seed})"

    print(f"\n=== Visual Check Sampling ({sampling_rule}) ===")
    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(4, 5, figsize=(20, 16), dpi=150)
    axes_flat = axes.flatten()

    for idx, (ax, (split, img_path, _lbl_path, boxes)) in enumerate(zip(axes_flat, sampled)):
        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            arr = np.asarray(im_rgb)

        ax.imshow(arr)
        ax.set_title(f"{split}/{img_path.stem[:14]} ({len(boxes)} boxes)", fontsize=9)
        ax.axis("off")

        cls_summary: list[str] = []
        for cls_id, xc, yc, bw, bh in boxes:
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            pw = bw * w
            ph = bh * h
            color = cmap(cls_id % 20)
            rect = patches.Rectangle((x1, y1), pw, ph, linewidth=2.0, edgecolor=color, facecolor="none")
            ax.add_patch(rect)
            label_txt = f"{cls_id}: {new_id_to_name[cls_id]}"
            cls_summary.append(label_txt)
            ax.text(
                max(2.0, x1),
                max(12.0, y1 - 3.0),
                label_txt,
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": color, "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
            )
        print(f"  {idx + 1:>2}. {split}/{img_path.name} -> {cls_summary}")

    plt.suptitle("Step 1 Visual Check: yolo_dataset_25 (20 random train/val samples)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_VISUAL_PNG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visual check grid -> {OUT_VISUAL_PNG}")


def main() -> None:
    old_id_to_name, old_id_to_vfn = load_and_validate_old_mapping()
    old_to_new, new_id_to_name, _ = build_new_mapping(old_id_to_name, old_id_to_vfn)
    print(f"Wrote {OUT_MAPPING_CSV} (25 classes, 0..24)")

    src_records = copy_and_remap_dataset(old_to_new, new_id_to_name)
    stats_rows, high_iou_pairs = verify_and_collect_stats(
        old_id_to_name, old_to_new, new_id_to_name, src_records
    )
    print_per_class_and_comparison_tables(stats_rows, high_iou_pairs)
    draw_visual_check(new_id_to_name, seed=42)
    print("\nStep 1 complete.")


if __name__ == "__main__":
    main()
