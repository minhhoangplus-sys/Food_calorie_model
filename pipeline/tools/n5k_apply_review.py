"""Turn the team's reviewed test boxes (n5k_test_reviewed.json from review_test.html) into YOLO test labels.

    python pipeline/tools/n5k_apply_review.py path/to/n5k_test_reviewed.json

Refuses unless every test plate is marked reviewed. Writes data/nutrition5k/yolo/test/labels/*.txt
and data/nutrition5k/yolo/test/REVIEWED (the detection scorer requires it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEST = REPO / "data" / "nutrition5k" / "yolo" / "test"


def to_yolo_lines(items: list[dict], w: int, h: int, cls_id: dict[str, int]) -> list[str]:
    out = []
    for it in items:
        x1, y1, x2, y2 = it["box"]
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        out.append(f"{cls_id[it['cls']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out


def main() -> None:
    review = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    drafts = json.loads((REPO / "data" / "nutrition5k" / "yolo" / "drafts.json").read_text())
    test_ids = sorted(k for k, v in drafts.items() if v["split"] == "test")
    missing = [i for i in test_ids if not review.get(i, {}).get("reviewed")]
    if missing:
        sys.exit(f"{len(missing)} test plates not reviewed yet, e.g. {missing[:3]}")
    table = json.loads((REPO / "data" / "nutrition_density_table.json").read_text())
    cls_id = {k: int(v["yolo_id"]) for k, v in table.items()}
    n = 0
    for i in test_ids:
        lines = to_yolo_lines(review[i]["items"], drafts[i]["w"], drafts[i]["h"], cls_id)
        (TEST / "labels" / f"{i}.txt").write_text("".join(l + "\n" for l in lines))
        n += len(lines)
    (TEST / "REVIEWED").write_text(Path(sys.argv[1]).name + "\n")
    print(f"wrote {len(test_ids)} reviewed test label files, {n} boxes")


if __name__ == "__main__":
    main()
