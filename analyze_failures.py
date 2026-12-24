"""
离线分析物块接近目标后，哪些动作可能让覆盖率下降。

先用 action_events 判断执行前是否预警，再看执行后的实际结果。
每个场景首次触发距离预警时，用 replay_shorter_action 试一次更短的动作。
整个分析读取评估时保存的轨迹，不改变原策略。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pusht.experiments import create_eval
from pusht.evaluation.rollout import make_env, state_from_info


# 这里只研究已经靠近目标的动作。0.80 是筛选范围，和环境判定成功的阈值不同。
MIN_COVERAGE = 0.80


def action_events(data, seed, exec_steps, reach_limit, drop_limit):
    """
    逐步检查一个场景中接近目标后的动作。

    输入：
        data 为保存的轨迹，包含 N+1 个状态、N 个动作和 N 个执行后的覆盖率。
        seed 为场景编号，exec_steps 为每次规划后连续执行的动作数。
        reach_limit 是距离预警阈值（像素），drop_limit 是单步退化阈值。

    输出：每次 yield 一个动作的记录字典，包含预警、执行前后覆盖率和退化标记。
    """
    actions = data["actions"]
    states = data["states"]
    coverage = data["coverages"]
    num_actions = len(actions)
    if len(states) != num_actions + 1 or len(coverage) != num_actions:
        raise ValueError(f"场景 {seed} 的状态、动作和覆盖率长度不一致")

    # 1. 找到每段动作的起点。旧轨迹没有保存起点时，根据执行窗口推算。
    if "plan_steps" in data:
        plan_steps = data["plan_steps"]
    else:
        plan_steps = range(0, num_actions, exec_steps)
    # 后面每一步都要判断是否为新段起点，用集合按下标查找。
    plan_starts = set(plan_steps)

    # 2. states[i] 是执行动作 i 之前的状态，coverage[i] 是执行之后的结果。
    # 初始覆盖率没有保存，所以从下标 1 开始，取上一步的结果作为当前覆盖率。
    for i in range(1, num_actions):
        before = float(coverage[i - 1])
        if before < MIN_COVERAGE:
            continue

        # 3. 距离预警。目标位置减去推动器当前位置，得到希望移动的位移向量。
        position = states[i, :2]
        target = actions[i]
        displacement = target - position
        distance = np.linalg.norm(displacement)
        reach = float(distance)
        warning = reach >= reach_limit

        # 4. 趋势预警。如果上一步已经回落了 1 个百分点，提示下一步可能继续回落。
        # 至少需要两个历史覆盖率。此时还不能查看本步执行后的结果。
        trend_warning = False
        if i >= 2:
            previous_coverage = float(coverage[i - 2])
            previous_drop = previous_coverage - before
            trend_warning = previous_drop >= 0.01

        # 5. 最后才读取实际结果，用来检验刚才的预警是否正确。
        after = float(coverage[i])
        current_drop = before - after
        degraded = current_drop >= drop_limit

        yield {
            "seed": seed,
            "step": i + 1,         # 记录给人看的步号，从 1 开始
            "new_plan": i in plan_starts,
            "before": before,
            "reach_px": reach,
            "warning": warning,
            "trend_warning": trend_warning,
            "after": after,
            "degraded": degraded,
        }


def replay_shorter_action(env, data, seed, step):
    """
    在相同场景中重放之前的动作，只将指定步的目标距离缩短一半。

    输入：仿真环境、原轨迹、场景种子和要修改的步号 step（从 1 开始）。
    输出：执行修改后的这一步得到的覆盖率，不能据此判断整局是否成功。
    """
    actions = data["actions"]
    states = data["states"]
    action_index = step - 1

    # 1. 从相同的初始状态出发，完整执行需要修改的动作之前的所有指令。
    env.reset(seed=seed)
    for i in range(action_index):
        _, _, done, truncated, info = env.step(actions[i])

        # 动作 i 执行后的状态应当与原轨迹的 states[i + 1] 一致。
        actual_state = state_from_info(info)
        expected_state = states[i + 1]
        same_state = np.allclose(
            actual_state,
            expected_state,
            rtol=0,
            atol=1e-4,
        )
        if done or truncated or not same_state:
            raise ValueError(f"场景 {seed} 的第 {i + 1} 步未能重现，停止对照")

    # 2. 取当前位置和原目标的中点，保持方向不变。
    position = states[action_index, :2]
    original_target = actions[action_index]
    displacement = original_target - position
    shorter_target = position + 0.5 * displacement

    # 3. 只执行这一个新动作，返回即时覆盖率。
    _, _, _, _, info = env.step(shorter_target)
    return float(info["coverage"])


def ratio_or_none(count, total):
    """输入命中数和总数，返回比例。没有可供统计的样本时返回 None。"""
    if total == 0:
        return None
    return count / total


def summarize_events(events, reach_limit, drop_limit):
    """
    统计两种预警规则的命中情况，以及缩短动作后的变化。

    输入：所有场景的动作记录列表、距离阈值和单步退化阈值。
    输出：写入 risk.json 的统计字典。
    """
    warnings = 0
    trend_warnings = 0
    drops = 0
    hits = 0
    trend_hits = 0

    replayed = 0
    shorter_better = 0
    shorter_worse = 0

    for row in events:
        # 1. 分别数出预警次数和实际发生的退化次数。
        if row["warning"]:
            warnings += 1
        if row["trend_warning"]:
            trend_warnings += 1

        # 2. 只有实际发生退化，同时提前发出预警，才算一次命中。
        if row["degraded"]:
            drops += 1
            if row["warning"]:
                hits += 1
            if row["trend_warning"]:
                trend_hits += 1

        # 3. 只有做过重放的记录才有 shorter_after。忽略极小的浮点误差。
        if "shorter_after" in row:
            replayed += 1
            change = row["shorter_after"] - row["after"]
            if change > 1e-5:
                shorter_better += 1
            elif change < -1e-5:
                shorter_worse += 1

    # 4. 精确率表示“预警中有多少是真的”，召回率表示“真的退化中有多少被发现”。
    precision = ratio_or_none(hits, warnings)
    recall = ratio_or_none(hits, drops)
    trend_precision = ratio_or_none(trend_hits, trend_warnings)
    trend_recall = ratio_or_none(trend_hits, drops)

    return {
        "min_coverage_before": MIN_COVERAGE,
        "reach_limit_px": reach_limit,
        "drop_limit": drop_limit,
        "actions": len(events),
        "warnings": warnings,
        "degradations": drops,
        "hits": hits,
        "precision": precision,
        "recall": recall,
        "base_rate": ratio_or_none(drops, len(events)),
        "trend_warnings": trend_warnings,
        "trend_hits": trend_hits,
        "trend_precision": trend_precision,
        "trend_recall": trend_recall,
        "replayed": replayed,
        "shorter_better": shorter_better,
        "shorter_worse": shorter_worse,
    }


def analyze(folder, reach_limit=20.0, drop_limit=0.05):
    """
    读取一次完整评估的轨迹，对每个场景做预警分析和一次可选的动作重放。

    输入：评估目录 folder、距离阈值（默认 20 像素）和回落阈值（默认 5 个百分点）。
    输出：新建的结果目录 Path，包含逐步明细 events.csv 和汇总 risk.json。
    """
    if not np.isfinite(reach_limit) or reach_limit <= 0:
        raise ValueError("指令距离阈值应为正的有限数")
    if not 0 < drop_limit <= 1:
        raise ValueError("覆盖率下降阈值应在 (0, 1] 内")

    # 1. 使用评估时的场景编号、步数上限和执行窗口。
    config_path = folder / "evaluation_config.json"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    events = []
    env = make_env(max_steps=config["max_steps"])
    try:
        for seed in config["seeds"]:
            # 2. 读取一条轨迹。action_events 每次只返回一个符合条件的动作。
            trajectory_path = folder / f"trajectory_seed_{seed}.npz"
            with np.load(trajectory_path) as data:
                rows = action_events(
                    data,
                    seed,
                    config["exec_steps"],
                    reach_limit,
                    drop_limit,
                )

                # 3. 同一场景只修改首次触发距离预警的动作，避免事后挑选回落最大的那一步。
                has_replayed = False
                for row in rows:
                    if row["warning"] and not has_replayed:
                        step = row["step"]
                        row["shorter_after"] = replay_shorter_action(env, data, seed, step)
                        has_replayed = True
                    events.append(row)
    finally:
        env.close()

    # 4. 所有场景统计完成后，分别保存逐步记录和汇总指标。
    result = summarize_events(events, reach_limit, drop_limit)
    output = create_eval(folder, "action_risk")
    events_path = output / "events.csv"
    fields = [
        "seed", "step", "new_plan", "before", "reach_px", "warning",
        "trend_warning", "after", "degraded", "shorter_after",
    ]
    with events_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)

    risk_path = output / "risk.json"
    with risk_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)

    print(folder.name, result)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线分析接近目标后的单步退化与首次预警干预")
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--reach-limit", type=float, default=20.0)
    parser.add_argument("--drop-limit", type=float, default=0.05)
    args = parser.parse_args()

    for folder in args.folders:
        output = analyze(folder, args.reach_limit, args.drop_limit)
        print("结果目录：", output)
