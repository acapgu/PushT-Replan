"""从未干预的 A 组轨迹恢复同一起点，比较继续原计划和只重规划一次的结果。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pusht.analysis.closed_loop import load_controller
from pusht.analysis.diagnose_degradation import MIN_COVERAGE, save_table
from pusht.analysis.intervention_window import new_plan
from pusht.analysis.paired_intervention import follow_branch, replay_prefix
from pusht.analysis.risk_control import PREVIOUS_DROP_LIMIT
from pusht.evaluation.rollout import make_env
from pusht.experiments import create_eval


GROUPS = {
    "fast": "尚未下滑，快速",
    "other": "尚未下滑，其余",
    "falling": "已经下滑",
}


def select_starts(data, max_steps, horizon):
    """
    输入一局 A 组轨迹、整局预算和比较窗口长度。
    依次返回每个可选动作的零基下标和分组。只使用执行前已经知道的信息。
    """
    coverage = data["coverages"].astype(float)
    for index in range(2, len(coverage)):
        if "eligible" in data:
            if not data["eligible"][index]:
                continue
        else:
            # 较早的闭环记录未单独保存可选步，按相同的接触规则恢复。
            if not data["touch"][index - 1] or coverage[index - 1] < MIN_COVERAGE:
                continue
        # 按整局的时间预算判断，不能根据实际轨迹长度排除提前成功的分支。
        if index + horizon > max_steps:
            continue

        previous_drop = coverage[index - 2] - coverage[index - 1]
        if previous_drop >= PREVIOUS_DROP_LIMIT:
            group = "falling"
        elif data["risk"][index]:
            group = "fast"
        else:
            group = "other"
        yield index, group


def compare_start(env, policy, data, seed, sample_seed, index):
    """
    输入环境、流匹配控制器、A 组轨迹、场景及采样种子、动作下标。
    返回两条分支在第 1、8 步的覆盖率。成功时以终止值补齐至窗口末尾。
    """
    states = data["states"]
    horizon = policy.exec_steps
    original = data["coverages"][index:index + horizon]
    threshold = env.unwrapped.success_threshold
    if len(original) < horizon and original[-1] <= threshold:
        raise ValueError("原轨迹未成功却提前结束，请检查评估记录")

    # 位置和角度无法描述全部动力学状态。先重放到本次动作执行之前。
    replay_prefix(env, seed, states, data["actions"], index)
    policy.reset(seed=sample_seed)
    for state in states[index - 1:index + 1]:
        observation = policy.obs_fn(state)
        policy.obs_history.append(observation)

    # 使用与在线 C 组相同的第一条候选。新计划的 8 步内不再触发干预。
    candidate_seed = sample_seed * 1_000_000 + index * 1_000 + 1
    branch, action = new_plan(policy, candidate_seed)
    target = np.clip(action, env.action_space.low, env.action_space.high)
    values, _ = follow_branch(env, branch, target, horizon)
    if len(values) != horizon:
        raise ValueError("新分支没有完成比较窗口")

    return {
        "before": float(data["coverages"][index - 1]),
        "a1": float(original[0]),
        "c1": values[0],
        "a8": float(original[-1]),
        "c8": values[-1],
    }


def summarize(rows, drop_limit, success_threshold):
    """
    输入同起点结果字典列表、单步回落阈值和成功阈值，覆盖率范围为 0 到 1。
    返回各组回落数、避免与新增次数、终点差（百分点）和窗口成功数。
    """
    results = []
    for name, label in GROUPS.items():
        group = [row for row in rows if row["group"] == name]
        if not group:
            continue
        old_drops = new_drops = avoided = added = 0
        old_wins = new_wins = 0
        changes = []
        for row in group:
            old = row["before"] - row["a1"] >= drop_limit
            new = row["before"] - row["c1"] >= drop_limit
            old_drops += int(old)
            new_drops += int(new)
            avoided += int(old and not new)
            added += int(new and not old)
            old_wins += int(row["a8"] > success_threshold)
            new_wins += int(row["c8"] > success_threshold)
            changes.append(row["c8"] - row["a8"])

        results.append({
            "阶段": label,
            "起点": len(group),
            "原回落": old_drops,
            "新回落": new_drops,
            "避免": avoided,
            "新增": added,
            "第8步覆盖率差_百分点": round(float(np.mean(changes)) * 100, 2),
            "原成功": old_wins,
            "新成功": new_wins,
        })
    return results


def main(source, quick=False):
    """
    输入 closed_loop 的输出目录和快速检查开关。完整模式使用全部可选起点。
    在源目录下新建结果目录并返回路径，逐局更新配对表以保留进度。
    """
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if "A" not in config["methods"] or config["exec_steps"] != 8:
        raise ValueError("需要包含 A 组且执行窗口为 8 步的闭环记录")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label = "gain_quick" if quick else "intervention_gain"
    output = create_eval(source, label)
    rows = []
    env = make_env(max_steps=config["max_steps"])
    threshold = env.unwrapped.success_threshold
    try:
        for run in config["runs"]:
            # 允许从其他本地项目目录读取评估记录，训练目录与闭环目录同级。
            model_dir = source.resolve().parent / run
            policy, training_seed = load_controller(model_dir, device)
            if policy.obs_horizon != 2 or policy.exec_steps != 8:
                raise ValueError("需要观察两帧、执行八步的控制器")
            for seed in config["seeds"]:
                path = source / f"{training_seed}_{seed}_A.npz"
                with np.load(path) as archive:
                    data = dict(archive)
                sample_seed = seed + config["sample_seed_offset"]
                starts = select_starts(data, config["max_steps"], policy.exec_steps)
                for index, group in starts:
                    row = {
                        "training_seed": training_seed,
                        "seed": seed,
                        "step": index + 1,
                        "group": group,
                    }
                    result = compare_start(env, policy, data, seed, sample_seed, index)
                    row.update(result)
                    rows.append(row)
                    if quick:
                        break
                if rows:
                    save_table(output / "pairs.csv", rows)
                    print(f"场景 {seed}，累计 {len(rows)} 个起点", flush=True)
                if quick and rows:
                    break
            if quick and rows:
                break
    finally:
        env.close()
    if not rows:
        raise ValueError("没有满足条件的起点，请使用更多场景")
    results = summarize(rows, config["drop_limit"], threshold)
    save_table(output / "summary.csv", results)
    for result in results:
        print(result)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="同起点比较一次重规划的收益")
    parser.add_argument("source", type=Path, help="闭环评估目录，如 outputs/closed_loop")
    parser.add_argument("--quick", action="store_true", help="只运行第一个可选起点")
    args = parser.parse_args()
    print("结果目录", main(args.source, args.quick))
