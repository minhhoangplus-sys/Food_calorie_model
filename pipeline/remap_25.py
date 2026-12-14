"""28-class -> 25-class label remapping (teammate's merge: chicken_breast+chicken_thigh -> chicken,
meat_loaf+pork_chop+steak -> red_meat). Mapping source: models/v1_25class/class_mapping_25.csv.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MAPPING_CSV = REPO / "models" / "v1_25class" / "class_mapping_25.csv"


@dataclass(frozen=True)
class Mapping:
    new_names: list[str]               # index = new id
    old_id_to_new: dict[int, int]
    old_name_to_new: dict[str, str]


def load_mapping(path: str | Path = DEFAULT_MAPPING_CSV) -> Mapping:
    names: dict[int, str] = {}
    id_map: dict[int, int] = {}
    name_map: dict[str, str] = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            nid, nname = int(r["new_id"]), r["class_name"]
            names[nid] = nname
            for oid, oname in zip(r["old_yolo_ids"].split(";"), r["old_class_names"].split(";")):
                id_map[int(oid)] = nid
                name_map[oname] = nname
    return Mapping([names[i] for i in sorted(names)], id_map, name_map)


def remap_label_text(text: str, m: Mapping) -> str:
    """Rewrite the class id (first column) of every YOLO label line; geometry is untouched."""
    out = []
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        p[0] = str(m.old_id_to_new[int(p[0])])
        out.append(" ".join(p))
    return "\n".join(out) + "\n" if out else ""


def remap_ingredient_map(ingr_to_class: dict[str, str], m: Mapping) -> dict[str, str]:
    return {k: m.old_name_to_new[v] for k, v in ingr_to_class.items()}
