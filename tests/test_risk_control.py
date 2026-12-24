"""使用模拟策略检查 C、F 的触发条件和采样方式，不加载权重或运行仿真。"""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from pusht.analysis.risk_control import RiskController, at_risk, eligible_step


def make_control(method):
    """输入组名，返回每步固定输出同一目标的测试控制器。"""
    space = Mock()
    space.low = np.zeros(2)
    space.high = np.full(2, 512)
    policy = Mock(return_value=np.array([30.0, 20.0]))
    return RiskController(policy, method, 5002, space, training_seed=43)


class RiskControlTests(unittest.TestCase):
    """验证两组共用的判断范围，以及只改变干预时机的实验设计。"""

    def test_contact_stage(self):
        """两组都要有足够的历史和接触，只有 C 根据回落量和位移大小筛选。"""
        self.assertFalse(eligible_step(0.85, True, None))
        self.assertFalse(eligible_step(0.79, True, 0.0))
        self.assertFalse(eligible_step(0.85, False, 0.0))
        self.assertTrue(eligible_step(0.80, True, 0.02))
        self.assertFalse(at_risk(0.80, True, 0.02, 6.0))
        self.assertFalse(at_risk(0.80, True, 0.0, 2.0))
        self.assertTrue(at_risk(0.80, True, 0.0, 6.0))

    def test_random_draws(self):
        """相同种子应复现抽签结果。不可选步不抽签，风险标志也不能改变 F 的结果。"""
        first = make_control("F")
        second = make_control("F")
        results = []
        for _ in range(100):
            self.assertFalse(first.should_trigger(False, False))
            actual = first.should_trigger(True, False)
            expected = second.should_trigger(True, True)
            self.assertEqual(actual, expected)
            results.append(actual)
        self.assertIn(True, results)
        self.assertIn(False, results)

    def test_same_replan(self):
        """强制两组在同一步触发，确认只采样一次、种子一致且后续使用新队列。"""
        seeds = []
        for method in ("C", "F"):
            control = make_control(method)
            if method == "F":
                control.trigger_rng = Mock()
                control.trigger_rng.random.return_value = 0.0

            state = np.zeros(5)
            control(state)
            control.observe(0.81, True)
            control(state)
            control.observe(0.82, True)
            state[0] = 6.0

            next_policy = Mock(return_value=np.array([12.0, 0.0]))
            target = np.array([9.0, 0.0])
            with patch("pusht.analysis.risk_control.new_plan") as sample:
                sample.return_value = (next_policy, target)
                action = control(state)
                np.testing.assert_array_equal(action, target)
                control.observe(0.83, False)
                np.testing.assert_array_equal(control(state), [12.0, 0.0])
                sample.assert_called_once()
                seeds.append(sample.call_args.args[1])
            self.assertEqual(control.choices, [0, 0, 1, 0])
        self.assertEqual(seeds[0], seeds[1])
