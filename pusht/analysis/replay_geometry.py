"""
在已有 A 组的真实轨迹上验证几何接管，无需网络权重。
运行 python -m pusht.analysis.replay_geometry closed_loop。
"""

import argparse

import numpy as np

from pusht.analysis.closed_loop import MAX_STEPS, evaluate_episode
from pusht.analysis.diagnose_degradation import save_table
from pusht.evaluation.rollout import make_env
from pusht.experiments import OUTPUTS, create_eval


class RecordedPolicy:
    """只按时间顺序提供 A 组的历史动作。几何接管后不会再使用它。"""

    def __init__(self, states, raw_actions):
        """输入原始状态序列 (N+1, 5)、动作序列 (N, 2)，初始化回放位置。"""
        self.states = states
        self.actions = raw_actions
        self.index = 0

    def reset(self, seed):
        """兼容原策略的重置接口。动作已经固定，采样种子不会改变记录。"""
        self.index = 0

    def __call__(self, state):
        """输入当前状态 (5,)，核对状态后返回对应目标 (2,)，防止轨迹分叉后继续回放。"""
        expected = self.states[self.index]
        if not np.allclose(state, expected, rtol=0, atol=1e-4):
            raise ValueError(f"第 {self.index + 1} 步状态与 A 组不一致")
        target = self.actions[self.index]
        self.index += 1
        return target


def replay(env, path):
    """输入 Push-T 环境和单局 A 组文件路径，返回两种策略的结果及前缀长度字典。"""
    training, scene, _ = path.stem.split("_")
    training_seed = int(training)
    seed = int(scene)
    sample_seed = seed + 1000
    with np.load(path) as data:
        policy = RecordedPolicy(data["states"], data["raw_actions"])
        coverage = data["coverages"]
        actions = data["actions"]

    # 接管后每一步都由 G 自己决策，直到真实环境成功或超时。
    row, trajectory = evaluate_episode(env, policy, "G", training_seed, seed, sample_seed)
    steps = policy.index
    same_actions = np.array_equal(trajectory["actions"][:steps], actions[:steps])
    same_coverage = np.allclose(
        trajectory["coverages"][:steps], coverage[:steps], atol=1e-6, rtol=0,
    )
    if not same_actions or not same_coverage:
        raise ValueError(f"{path.name} 的接管前轨迹未能重现")

    return {
        "training_seed": training_seed,
        "seed": seed,
        "sample_seed": sample_seed,
        "A_success": bool(coverage[-1] > env.unwrapped.success_threshold),
        "G_success": row["success"],
        "A_steps": len(actions),
        "G_steps": row["steps"],
        "A_final": float(coverage[-1]),
        "G_final": row["final_coverage"],
        "A_peak": float(max(coverage)),
        "G_peak": row["max_coverage"],
        "prefix_steps": steps,
        "handover": bool(row["triggers"]),
        "strokes": row["strokes"],
    }


def main(folders):
    """输入 outputs 下的评估目录名列表，保存逐局结果并返回输出目录。"""
    records = []
    env = make_env(max_steps=MAX_STEPS)
    try:
        for folder in folders:
            paths = sorted((OUTPUTS / folder).glob("*_A.npz"))
            if not paths:
                raise ValueError(f"{folder} 中未找到 A 组轨迹")
            for path in paths:
                records.append(replay(env, path))
    finally:
        env.close()

    output = create_eval(OUTPUTS, "geometry_replay")
    save_table(output / "episodes.csv", records)
    original = sum(row["A_success"] for row in records)
    improved = sum(row["G_success"] for row in records)
    print(f"共 {len(records)} 局，A 成功 {original} 次，G 成功 {improved} 次。")
    print("结果目录：", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="回放原计划前缀，验证几何精调")
    parser.add_argument("folders", nargs="+", help="已有 A 组记录的目录名")
    main(parser.parse_args().folders)
