"""
在项目根目录运行 python -m unittest tests.test_policy -v，无需示范数据或显卡。

每个测试先构造能手算的小例子，再调用项目里的函数，最后检查结果。
assertEqual 检查两个值相等，assertAlmostEqual 用来比较可能有舍入误差的小数。
"""

import unittest

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from analyze_failures import action_events
from pusht.data.data_pipeline import perturb_actions
from pusht.models.diffusion import make_scheduler
from pusht.training.engine import train_one_epoch
from evaluate_policy import checkpoint_label
from pusht.models.flow_matching import TIME_SCALE, prepare_flow_batch, sample_flow_actions
from pusht.evaluation.metrics import episode_metrics, outcome_counts
from study_quality import summarize_repeats


class ConstantVelocity(torch.nn.Module):
    """代替真实 U-Net 的测试网络，每次都预测相同的速度，方便手算积分结果。"""

    act_horizon = 16
    act_dim = 2

    def forward(self, actions, time, observations):
        """与真实网络接收相同的三个输入，返回与动作同形、每个坐标速度都为 2 的张量。"""
        return torch.full_like(actions, 2)


class PolicyTests(unittest.TestCase):
    """unittest 会自动运行下面以 test_ 开头的方法。"""

    def test_label_boundaries(self):
        """检查标签错位不会跨过示范边界，坐标抖动只修改训练集的动作副本。"""
        # 1. 构造三条示范，每条三帧，每帧包含两个目标坐标。
        # 训练集使用第 0、2 条示范，中间的第 1 条留作验证。
        coordinates = np.arange(18, dtype=np.float32)
        actions = coordinates.reshape(9, 2)
        original = actions.copy()
        ends = [3, 6, 9]
        train_ids = [0, 2]

        # 2. 配上未来一帧的动作。第 2 帧已经到达第一条示范的末尾，只能重复自己。
        shifted = perturb_actions(
            actions, ends, train_ids,
            noise_std=0, shift=1, seed=42,
        )
        future_indices = [1, 2, 2, 3, 4, 5, 7, 8, 8]
        expected_shifted = original[future_indices]
        np.testing.assert_array_equal(shifted, expected_shifted)

        # 3. 配上过去一帧的动作。每条示范的第一帧同样不能越界。
        delayed = perturb_actions(
            actions, ends, train_ids,
            noise_std=0, shift=-1, seed=42,
        )
        past_indices = [0, 0, 1, 3, 4, 5, 6, 6, 7]
        expected_delayed = original[past_indices]
        np.testing.assert_array_equal(delayed, expected_delayed)

        # 4. 加噪声后，验证集的第 3、4、5 帧保持原样，训练集应有变化。
        jitter = perturb_actions(
            actions, ends, train_ids,
            noise_std=8, shift=0, seed=42,
        )
        np.testing.assert_array_equal(jitter[3:6], original[3:6])
        training_unchanged = np.array_equal(jitter[:3], original[:3])
        self.assertFalse(training_unchanged)

        # 5. 用相同种子再次加噪，结果应相同，传入的原数组也应保持原样。
        repeated_jitter = perturb_actions(
            actions, ends, train_ids,
            noise_std=8, shift=0, seed=42,
        )
        np.testing.assert_array_equal(jitter, repeated_jitter)
        np.testing.assert_array_equal(actions, original)

        # 单因素实验中不能同时设置错位与抖动。这里预期函数主动报错。
        with self.assertRaises(ValueError):
            perturb_actions(actions, ends, train_ids, noise_std=8, shift=1, seed=42)

    def test_checkpoint_label(self):
        """命令行传入的字符串和代码传入的整数，应指向同一个中间存档。"""
        command_line_label = checkpoint_label("12")
        training_label = checkpoint_label(12)
        last_label = checkpoint_label("last")

        self.assertEqual(command_line_label, "epoch12")
        self.assertEqual(training_label, "epoch12")
        self.assertEqual(last_label, "last")
        with self.assertRaises(ValueError):
            checkpoint_label(-1)

    def test_repeated_scenes(self):
        """两个场景各测试两个训练种子，每组有四条记录，但仍然只有两个场景。"""
        # 1. 每行分别给出场景编号、训练种子、原标签组和错位组的最终覆盖率。
        # 两个场景中，错位分别使两次训练的结果下降 0.1 和 0.3，平均下降 0.2。
        cases = [
            (1000, 42, 0.8, 0.7),
            (1000, 43, 0.8, 0.5),
            (1001, 42, 0.8, 0.7),
            (1001, 43, 0.8, 0.5),
        ]

        # 2. 按实际实验的字段整理成逐场景记录。同一场景两组共用采样种子。
        rows = []
        for shift in (0, 1):
            for scene_seed, train_seed, clean_final, shifted_final in cases:
                if shift == 0:
                    final = clean_final
                else:
                    final = shifted_final

                row = {
                    "policy": "flow_unet",
                    "sampler": "flow",
                    "inference_steps": 10,
                    "epoch": 12,
                    "shift_frames": shift,
                    "noise_std_px": 0,
                    "seed": scene_seed,
                    "training_seed": train_seed,
                    "sample_seed": scene_seed + 1000,
                    "success": False,
                    "max_coverage": 0.9,
                    "final_coverage": final,
                    "coverage_drop": 0.9 - final,
                }
                rows.append(row)

        # 3. 第 0 行为原标签组，第 1 行为错位组。两个场景的回落都增加了 0.2，
        # 所以无论重采样抽中哪一个，区间上下限都应是 0.2。
        results = summarize_repeats(rows)
        shifted_result = results[1]
        self.assertEqual(shifted_result["scenes"], 2)
        self.assertEqual(shifted_result["episodes"], 4)
        self.assertAlmostEqual(shifted_result["final_coverage_delta"], -0.2)
        self.assertAlmostEqual(shifted_result["coverage_drop_low"], 0.2)
        self.assertAlmostEqual(shifted_result["coverage_drop_high"], 0.2)

        # 4. 故意漏掉一行或重复一行，这两种情况都应拒绝汇总。
        missing_rows = rows[:-1]
        duplicate_rows = rows + rows[:1]
        with self.assertRaises(ValueError):
            summarize_repeats(missing_rows)
        with self.assertRaises(ValueError):
            summarize_repeats(duplicate_rows)

    def test_ema_after_update(self):
        """用只有一个权重的网络，检查每次优化之后是否正确更新指数移动平均权重。"""
        # 1. 权重从 0 开始，输入和目标均为 1，不使用偏置。
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.weight)
        batch = {
            "obs": torch.ones(1, 1),
            "action": torch.ones(1, 1),
        }

        # 2. 使用同一个批次做两次梯度下降。
        average_fn = get_ema_multi_avg_fn(0.75)
        ema_model = AveragedModel(model, multi_avg_fn=average_fn)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
        loss_fn = torch.nn.MSELoss()
        batches = [batch, batch]
        train_one_epoch(
            model,
            batches,
            optimizer,
            loss_fn,
            device="cpu",
            ema_model=ema_model,
        )

        # 3. 第一次更新后权重是 0.5，EMA 首次直接复制它。第二次权重是 0.75。
        # 此时 EMA 应为 0.75 × 0.5 + 0.25 × 0.75 = 0.5625。
        raw_weight = model.weight.item()
        averaged_weight = ema_model.module.weight.item()
        self.assertEqual(raw_weight, 0.75)
        self.assertEqual(averaged_weight, 0.5625)

    def test_schedule(self):
        """检查十步 DDIM 沿用训练的噪声日程，且推理裁剪设置不会改动原调度器。"""
        original = make_scheduler()
        training_config = dict(original.config)
        ddim = make_scheduler(
            config=training_config,
            sampler="ddim",
            clip_range=1.5,
        )
        ddim.set_timesteps(10)

        # 推理只选 10 个时刻，但它们仍然来自同一套训练噪声日程。
        self.assertEqual(len(ddim.timesteps), 10)
        torch.testing.assert_close(ddim.alphas_cumprod, original.alphas_cumprod)
        self.assertFalse(original.config.clip_sample)
        self.assertTrue(ddim.config.clip_sample)

    def test_flow_direction(self):
        """从任意插值点沿目标速度走完剩余时间，应正好恢复专家动作。"""
        generator = torch.Generator()
        generator.manual_seed(1)
        observations = torch.zeros(4, 2, 20)
        clean_actions = torch.randn(4, 16, 2, generator=generator)

        model_inputs, velocity = prepare_flow_batch(observations, clean_actions, generator)
        mixed_actions, model_time, _ = model_inputs

        # 先把网络输入的时间还原到 0 到 1，再为每个样本计算剩余位移。
        current_time = model_time / TIME_SCALE
        remaining_time = 1 - current_time
        remaining_time = remaining_time[:, None, None]
        remaining_distance = remaining_time * velocity
        recovered_actions = mixed_actions + remaining_distance
        torch.testing.assert_close(recovered_actions, clean_actions)

    def test_flow_sampling(self):
        """用常数速度 2 积分一个时间单位，最终结果应等于初始噪声加 2。"""
        observations = torch.zeros(4, 2, 20)
        model = ConstantVelocity()

        # 先生成用于手算的起点，再重置随机数种子，让采样函数从相同的起点出发。
        generator = torch.Generator()
        generator.manual_seed(1)
        initial_noise = torch.randn(4, 16, 2, generator=generator)
        expected_actions = initial_noise + 2

        generator.manual_seed(1)
        predicted_actions = sample_flow_actions(
            model,
            observations,
            inference_steps=5,
            generator=generator,
        )
        torch.testing.assert_close(predicted_actions, expected_actions)

    def test_episode_indices(self):
        """用三步轨迹检查规划交界处的距离和预警发生的时刻。"""
        trajectory = {
            "actions": np.array([[0, 0], [2, 0], [30, 0]]),
            "states": np.zeros((4, 5)),
            "coverages": np.array([0.92, 0.89, 0.80]),
            "touch": np.array([False, True, True]),
        }

        # 1. 动作下标 0、2 是新段起点。段内距离为 2，段间距离为 30 - 2 = 28。
        plan_steps = [0, 2]
        plan_ms = [15, 12]
        metrics = episode_metrics(trajectory, plan_steps, plan_ms)
        self.assertEqual(metrics["first_contact_step"], 2)
        self.assertEqual(metrics["boundary_delta"], 28)
        self.assertEqual(metrics["within_delta"], 2)

        # 2. 第一步没有历史覆盖率，所以两条记录分别对应第二步和第三步。
        events = action_events(
            trajectory, seed=1, exec_steps=2,
            reach_limit=20, drop_limit=0.05,
        )
        rows = list(events)
        second_step = rows[0]
        third_step = rows[1]
        self.assertFalse(second_step["trend_warning"])
        self.assertTrue(third_step["warning"])
        self.assertTrue(third_step["trend_warning"])
        self.assertTrue(third_step["degraded"])

        # 3. 只改最后一步的结果。退化标签应改变，执行前的两项预警都应保持原样。
        trajectory["coverages"][-1] = 0.94
        updated_events = action_events(
            trajectory, seed=1, exec_steps=2,
            reach_limit=20, drop_limit=0.05,
        )
        updated_rows = list(updated_events)
        last_step = updated_rows[-1]
        self.assertFalse(last_step["degraded"])
        self.assertTrue(last_step["warning"])
        self.assertTrue(last_step["trend_warning"])

    def test_outcomes(self):
        """四个场景分别对应四类结果，每个场景只统计一次。"""
        rows = [
            {"success": True},
            {"success": False, "first_near_step": None},
            {"success": False, "first_near_step": 3, "final_coverage": 0.89},
            {"success": False, "first_near_step": 4, "final_coverage": 0.90},
        ]
        expected = {
            "successes": 1,
            "never_near": 1,
            "lost_near": 1,
            "ended_near": 1,
        }
        counts = outcome_counts(rows)
        self.assertEqual(counts, expected)


if __name__ == "__main__":
    unittest.main()
