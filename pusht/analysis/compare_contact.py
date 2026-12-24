"""对已保存的 Push-T 轨迹重放实际动作，统计推动器与 T 形块的接触。

使用项目原有的 gym-pusht 0.1.8、pymunk 6.11.1。
通过 --folder 指定要分析的评估目录。
"""
import argparse
from pathlib import Path

import numpy as np

from pusht.evaluation.rollout import make_env, state_from_info, track_block_contact


def contact_metrics(touch, coverage):
    """
    统计推动器接触物块期间的覆盖率变化。

    输入：touch 是 N 步的布尔数组，coverage 是包含初始值的 N+1 个覆盖率。

    输出：
        依次返回首次接触步数、接触总步数、接触时累计增加量和累计减少量。
        步数从 1 开始，未接触时首项为 None，增减量均为非负浮点数。
    """
    steps = np.flatnonzero(touch)
    first = int(steps[0]) + 1 if steps.size else None
    delta = np.diff(coverage)
    change = delta[touch]
    gain = change[change > 0].sum()
    loss = -change[change < 0].sum()
    return first, len(steps), float(gain), abs(float(loss))


def replay(env, seed, path):
    """
    按保存的实际动作重放场景，逐步核对状态和覆盖率并记录接触。

    输入：环境 env、初始场景种子 seed 和轨迹文件路径 path。

    输出：
        touch 为逐步接触标记数组 (N,)，每步只要接触一次就记为 True。
        coverage 为含初始值的覆盖率数组 (N+1,)，N 为执行步数。
    """
    with np.load(path) as data:
        states = data["states"]
        actions = data["actions"]
        saved_coverage = data["coverages"]
    if len(states) != len(actions) + 1 or len(saved_coverage) != len(actions):
        raise ValueError(f"{path.name} 的状态、动作和覆盖率长度不匹配")

    _, info = env.reset(seed=seed)
    sim = env.unwrapped
    touch = track_block_contact(env)
    coverage = np.r_[sim._get_coverage(), saved_coverage.astype(float)]

    if not np.allclose(state_from_info(info), states[0], rtol=0, atol=1e-4):
        raise ValueError(f"{path.name} 初始状态不一致")
    for index, action in enumerate(actions):
        touch.append(False)
        _, _, done, truncated, info = env.step(action)
        same_state = np.allclose(state_from_info(info), states[index + 1], rtol=0, atol=1e-4)
        same_coverage = abs(info["coverage"] - saved_coverage[index]) < 1e-5
        if not same_state or not same_coverage:
            raise ValueError(f"{path.name} 第 {index + 1} 步与原记录不一致")
        if (done or truncated) and index + 1 < len(actions):
            raise ValueError(f"{path.name} 重放提前结束")
    return np.asarray(touch, dtype=bool), coverage


def report(env, folder):
    """在环境 env 中重放评估目录 folder 下的轨迹，打印逐场景接触指标和汇总结果，无返回值。"""
    print(f"\n{folder}")
    print("场景  首次接触步  接触步/总步    累计增加   累计减少  初始   最高   最终")
    first_steps = []
    total_hits = total_steps = valid = 0
    paths = sorted(folder.glob("trajectory_seed_*.npz"))
    if not paths:
        raise FileNotFoundError(f"{folder} 下没有逐局评估轨迹")
    for path in paths:
        seed = int(path.stem.removeprefix("trajectory_seed_"))
        try:
            touch, coverage = replay(env, seed, path)
        except (FileNotFoundError, KeyError, ValueError) as error:
            print("跳过", seed, error)
            continue
        first, hits, gain, loss = contact_metrics(touch, coverage)
        if first is not None:
            first_steps.append(first)
        total_hits += hits
        total_steps += len(touch)
        valid += 1
        print(f"{seed}  {str(first or '无'):>6}     {hits:3d}/{len(touch):3d}      "
              f"{gain:.3f}     {loss:.3f}    {coverage[0]:.3f}  "
              f"{coverage[1:].max():.3f}  {coverage[-1]:.3f}")
    if valid:
        print(f"验证通过 {valid}/{len(paths)}，未接触 {valid - len(first_steps)} 条，"
              f"接触步占比 {total_hits / total_steps:.2%}")
        if first_steps:
            print(f"有接触场景的首次接触步数中位数 {np.median(first_steps):.1f}")


def main():
    """重放 --folder 指定目录中的逐局轨迹，打印接触统计。"""
    parser = argparse.ArgumentParser(description="重放策略轨迹并统计接触")
    parser.add_argument("--folder", type=Path, required=True, help="评估结果目录")
    args = parser.parse_args()
    env = make_env(max_steps=300)
    try:
        report(env, args.folder)
    finally:
        env.close()


if __name__ == "__main__":
    main()
