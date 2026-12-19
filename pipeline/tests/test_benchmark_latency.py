import sys
import unittest
from pathlib import Path

_PIPE = Path(__file__).resolve().parents[1]  # pipeline/ + its tools/ and eval/ folders
for _p in (_PIPE, _PIPE / "tools", _PIPE / "eval"):
    sys.path.insert(0, str(_p))

from benchmark_latency import timing_stats  # noqa: E402


class TestTimingStats(unittest.TestCase):
    def test_stats(self):
        rows = [{"total_ms": float(v), "yolo_ms": 1.0} for v in range(1, 101)]
        s = timing_stats(rows)
        self.assertEqual(s["total_ms"]["n"], 100)
        self.assertAlmostEqual(s["total_ms"]["mean"], 50.5)
        self.assertAlmostEqual(s["total_ms"]["median"], 50.5)
        self.assertAlmostEqual(s["total_ms"]["p95"], 95.05, places=2)
        self.assertEqual(s["yolo_ms"]["median"], 1.0)

    def test_missing_stage_is_skipped_per_row(self):
        s = timing_stats([{"total_ms": 10.0}, {"total_ms": 20.0, "sam_ms": 5.0}])
        self.assertEqual(s["sam_ms"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
