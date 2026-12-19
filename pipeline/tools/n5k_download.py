"""Download the Nutrition5k overhead dishes that are >=90% (by mass) our 28 classes.

    python pipeline/tools/n5k_download.py [--min-frac 0.9]

Writes data/nutrition5k/{metadata,dish_ids,dishes/<id>/rgb.png+depth_raw.png,selected.csv}.
Re-running skips files that already exist.
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ (app modules) + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))
from n5k_data import mapped_fraction, parse_dish_line  # noqa: E402

BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/"
OUT = Path(__file__).resolve().parents[2] / "data" / "nutrition5k"


def fetch(rel: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(BASE + rel, timeout=60) as r, tmp.open("wb") as f:
        f.write(r.read())
    tmp.rename(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frac", type=float, default=0.9)
    args = ap.parse_args()

    split = {}
    for s in ("train", "test"):
        p = fetch(f"dish_ids/splits/depth_{s}_ids.txt", OUT / "dish_ids" / f"depth_{s}_ids.txt")
        for i in p.read_text().split():
            split[i] = s

    rows = []
    for cafe in ("cafe1", "cafe2"):
        p = fetch(f"metadata/dish_metadata_{cafe}.csv", OUT / "metadata" / f"dish_metadata_{cafe}.csv")
        for line in p.read_text(encoding="utf-8").splitlines():
            d = parse_dish_line(line)
            if d and d.dish_id in split and mapped_fraction(d) >= args.min_frac:
                rows.append((d.dish_id, split[d.dish_id], round(mapped_fraction(d), 3)))

    ok = []
    for n, (dish_id, s, frac) in enumerate(rows, 1):
        try:
            for f in ("rgb.png", "depth_raw.png"):
                fetch(f"imagery/realsense_overhead/{dish_id}/{f}", OUT / "dishes" / dish_id / f)
            ok.append((dish_id, s, frac))
        except Exception as exc:  # missing imagery for a listed id
            print(f"skip {dish_id}: {exc}")
        if n % 50 == 0:
            print(f"{n}/{len(rows)}")

    with (OUT / "selected.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "split", "mapped_fraction"])
        w.writerows(ok)
    size = sum(p.stat().st_size for p in (OUT / "dishes").rglob("*.png")) / 1e6
    print(f"dishes {len(ok)} (train {sum(r[1] == 'train' for r in ok)}, test {sum(r[1] == 'test' for r in ok)}), {size:.0f} MB")


if __name__ == "__main__":
    main()
