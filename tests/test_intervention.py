"""用小型模拟记录检查回落统计、时间边界和分支配对。"""

import unittest

import numpy as np

from pusht.analysis.control_summary import rates, warning_counts
from pusht.analysis.intervention_gain import select_starts, summarize


class InterventionTests(unittest.TestCase):
    def setUp(self):
        # 第 3 步前尚未明显下滑，第 3 步从 90% 降到 83%，之后回升。
        self.data = {
            "coverages": np.array([0.89, 0.90, 0.83, 0.96]),
            "touch": np.array([False, True, True, False]),
            "risk": np.array([False, False, True, False]),
        }

    def test_warning_uses_previous_contact(self):
        config = {"min_coverage": 0.8, "previous_drop_limit": 0.01, "drop_limit": 0.05}
        counts = warning_counts(self.data, config)
        np.testing.assert_array_equal(counts, [1, 1, 1, 1])
        self.data["touch"][1] = False
        counts = warning_counts(self.data, config)
        np.testing.assert_array_equal(counts, [0, 0, 0, 0])

    def test_remaining_budget(self):
        # 实际第 4 步已成功。只要时间预算还够，提前成功的起点也保留。
        starts = list(select_starts(self.data, max_steps=10, horizon=8))
        self.assertEqual(starts, [(2, "fast")])
        self.data["eligible"] = np.array([False, False, True, True])
        starts = list(select_starts(self.data, max_steps=11, horizon=8))
        self.assertEqual(starts, [(2, "fast"), (3, "falling")])

    def test_avoided_and_added(self):
        rows = [
            dict(group="fast", before=.9, a1=.8, c1=.9, a8=.8, c8=.96),
            dict(group="fast", before=.9, a1=.9, c1=.8, a8=.9, c8=.82),
        ]
        summary = summarize(rows, drop_limit=.05, success_threshold=.95)[0]
        self.assertEqual(summary["避免"], 1)
        self.assertEqual(summary["新增"], 1)
        self.assertEqual(summary["第8步覆盖率差_百分点"], 4)
        self.assertEqual(summary["新成功"], 1)

    def test_empty_denominator(self):
        # 没有进入高覆盖区时，回落率未知，不能记成 0%。
        totals = np.array([[1, 0, .3, .1, 0, 0, 10, 0, 20]])
        self.assertTrue(np.isnan(rates(totals)[0, 3]))


if __name__ == "__main__":
    unittest.main()
