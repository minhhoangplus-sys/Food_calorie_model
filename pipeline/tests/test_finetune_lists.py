import sys
import tempfile
import unittest
from pathlib import Path

import yaml

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from finetune_n5k import build_lists  # noqa: E402


def touch(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


class TestBuildLists(unittest.TestCase):
    def test_lists_use_given_dirs_and_hold_out_is_seeded(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            vfn, n5k, work = td / "vfn", td / "n5k", td / "work"
            for i in range(3):
                touch(vfn / "images" / "train" / f"t{i}.jpg")
            for i in range(2):
                touch(vfn / "images" / "val" / f"v{i}.jpg")
            for i in range(10):
                touch(n5k / "train" / "images" / f"d{i}.png")
            (vfn / "data.yaml").write_text(yaml.safe_dump({"nc": 2, "names": {0: "a", 1: "b"}}))
            out = build_lists(repeat=4, n5k_val=3, vfn=vfn, n5k=n5k, work=work)
            lines = (work / "train.txt").read_text().split()
            self.assertEqual(len(lines), 3 + 7 * 4)
            self.assertTrue(all(str(td) in l for l in lines))
            hold1 = (work / "n5k_val_ids.txt").read_text()
            build_lists(repeat=4, n5k_val=3, vfn=vfn, n5k=n5k, work=work)
            self.assertEqual(hold1, (work / "n5k_val_ids.txt").read_text())
            self.assertEqual(len((work / "val.txt").read_text().split()), 2 + 3)
            self.assertEqual(yaml.safe_load(out.read_text())["nc"], 2)


if __name__ == "__main__":
    unittest.main()
