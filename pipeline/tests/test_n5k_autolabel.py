import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from n5k_autolabel import merge_portions  # noqa: E402


class TestMerge(unittest.TestCase):
    def test_touching_pieces_become_one_portion(self):
        boxes = [[0, 0, 10, 10], [12, 0, 22, 10], [100, 100, 110, 110]]
        out = merge_portions(boxes, [0.5, 0.3, 0.4], gap_px=5, min_best=0.25)
        self.assertEqual(sorted(b for b, _ in out), [[0, 0, 22, 10], [100, 100, 110, 110]])

    def test_group_kept_only_if_best_score_high_enough(self):
        out = merge_portions([[0, 0, 10, 10], [50, 50, 60, 60]], [0.2, 0.6], gap_px=5, min_best=0.25)
        self.assertEqual([b for b, _ in out], [[50, 50, 60, 60]])

    def test_chain_merges_transitively(self):
        boxes = [[0, 0, 10, 10], [12, 0, 22, 10], [24, 0, 34, 10]]
        out = merge_portions(boxes, [0.5, 0.5, 0.5], gap_px=5, min_best=0.25)
        self.assertEqual([b for b, _ in out], [[0, 0, 34, 10]])


if __name__ == "__main__":
    unittest.main()
