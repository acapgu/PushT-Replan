"""
第二阶段：从相同的执行起点，比较原指令与只缩短当前一步的指令。
在项目根目录运行 python -m pusht.analysis.paired_intervention。
读取已有权重，不训练模型，不修改原来的轨迹。
"""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_policy import build_policy
from pusht.analysis.diagnose_degradation import DROP_LIMIT, HORIZON, save_table
from pusht.evaluation.inference import load_policy
from pusht.evaluation.rollout import make_env, state_from_info
from pusht.experiments import OUTPUTS, PROJECT_DIR, create_eval


def select_starts(folder):
    """
    输入上一阶段的 contact_risk 目录，返回按模型、场景和动作下标分组的起点。
    只看执行前已知的条件，保留所有满足条件的动作，包括原本不会失手的动作。
    """
    groups = {}
    path = folder / "steps.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            # 1. 接触后的快速移动，且上一步还没有明显回落。
            # 沿用原表的分组，避免重新使用四舍五入后的 4.52 导致边界变化。
            if row["pusher_px_group"] != "高":
                continue
            if float(row["previous_drop"]) >= 0.01:
                continue

            # 2. 同一个模型只加载一次，同一场景只需要恢复一次策略的采样顺序。
            directory = PROJECT_DIR / row["eval_dir"]
            if directory not in groups:
                groups[directory] = {}
            scenes = groups[directory]
            seed = int(row["seed"])
            if seed not in scenes:
                scenes[seed] = {}

            index = int(row["step"]) - 1
            if index in scenes[seed]:
                raise ValueError(f"重复的起点：{directory.name}，场景 {seed}，下标 {index}")
            scenes[seed][index] = row
    return groups


def copy_controller(policy):
    """
    输入已经给出当前指令的策略，返回一个控制器副本。
    两个分支共用只读的流匹配网络，各自维护观察、剩余动作和随机数状态。
    """
    branch = copy.copy(policy)
    branch.obs_history = policy.obs_history.copy()
    branch.action_queue = policy.action_queue.copy()
    branch.rng = torch.Generator(device=policy.device)
    branch.rng.set_state(policy.rng.get_state())
    return branch


def replay_prefix(env, seed, states, actions, index):
    """
    从场景初始状态重放到动作 index 之前，恢复物块运动和接触历史。
    返回当前状态。仅设置位置和角度会丢失速度，所以必须重放完整前缀。
    """
    _, info = env.reset(seed=seed)
    for i in range(index):
        _, _, done, truncated, info = env.step(actions[i])
        if done or truncated:
            raise ValueError(f"场景 {seed} 在到达起点前已结束")

    state = state_from_info(info)
    if not np.allclose(state, states[index], rtol=0, atol=1e-4):
        raise ValueError(f"场景 {seed} 第 {index + 1} 步之前的状态未能重现")
    return state


def follow_branch(env, policy, target, horizon):
    """
    输入已恢复的环境、控制器、当前要执行的目标和相同的评估步数。
    返回逐步覆盖率列表和窗口内是否成功。成功提前结束时沿用成功覆盖率。
    """
    branch = copy_controller(policy)
    values = []
    for offset in range(horizon):
        # 当前指令已从队列取出。从下一步起读取本分支的新状态，走原有控制逻辑。
        if offset > 0:
            state = state_from_info(info)
            action = branch(state)
            target = np.clip(action, env.action_space.low, env.action_space.high)

        _, _, done, truncated, info = env.step(target)
        coverage = float(info["coverage"])
        values.append(coverage)
        if info["is_success"]:
            while len(values) < horizon:
                values.append(coverage)
            return values, True
        if done or truncated:
            break
    return values, False


def compare_start(env, policy, data, row, max_steps):
    """
    对一个仍在运行的起点执行两次分支实验，返回一行配对结果。
    两次均从原始前缀出发，之前的干预不传递到其他起点。
    """
    states, actions, coverage = data
    seed = int(row["seed"])
    index = int(row["step"]) - 1
    before = float(coverage[index - 1])

    # 1. 如果离超时已经不足 8 步，两边都只评估当步，避免比较不同长度的窗口。
    horizon = HORIZON
    if max_steps - index < HORIZON:
        horizon = 1

    # 2. 原指令分支。先检查它能否重现已有轨迹，再解释干预的效果。
    position_state = replay_prefix(env, seed, states, actions, index)
    original_target = actions[index]
    original, original_win = follow_branch(env, policy, original_target, horizon)
    reference = coverage[index:index + horizon]
    same_steps = len(reference)
    if len(original) != horizon:
        raise ValueError("原分支提前结束，无法进行等长比较")
    replayed = original[:same_steps]
    matches = np.allclose(replayed, reference, rtol=0, atol=1e-5)
    if not matches:
        raise ValueError(f"场景 {seed} 第 {index + 1} 步原分支未重现，请核对权重和设备")

    # 3. 只把目标点移到推动器和原目标的中点。物理系统实际移动多少仍由仿真决定。
    replay_prefix(env, seed, states, actions, index)
    position = position_state[:2]
    displacement = original_target - position
    shorter_target = position + 0.5 * displacement
    shorter, shorter_win = follow_branch(env, policy, shorter_target, horizon)
    if len(shorter) != horizon:
        raise ValueError("干预分支提前结束，无法进行等长比较")

    # 4. 区分避免了原有回落，还是引发了新的回落。
    original_drop = before - original[0] >= DROP_LIMIT
    shorter_drop = before - shorter[0] >= DROP_LIMIT
    # 只区分当前指令的位置。块中缩短一步也不会清空原动作队列。
    location = "块中"
    if int(row["position"]) == 1:
        location = "块首"
    result = {
        "training_seed": row["training_seed"],
        "seed": seed,
        "step": index + 1,
        "position": row["position"],
        "location": location,
        "contact": row["contact"],
        "reach_group": row["reach_px_group"],
        "before": before,
        "original_1": original[0],
        "shorter_1": shorter[0],
        "original_drop": original_drop,
        "shorter_drop": shorter_drop,
        "original_8": None,
        "shorter_8": None,
        "original_win_8": None,
        "shorter_win_8": None,
    }
    if horizon == HORIZON:
        result["original_8"] = original[-1]
        result["shorter_8"] = shorter[-1]
        result["original_win_8"] = original_win
        result["shorter_win_8"] = shorter_win
    return result


def evaluate_model(directory, scenes, device):
    """加载一个流匹配模型，逐场恢复原控制器并返回全部起点的配对记录。"""
    config_path = directory / "evaluation_config.json"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    if config["policy_type"] != "flow_unet":
        raise ValueError("此实验只用于流匹配模型")

    checkpoint_name = Path(config["checkpoint"]).name
    checkpoint_path = directory.parent / checkpoint_name
    model, stats, checkpoint = load_policy(checkpoint_path, device, weights=config["weights"])
    policy, _ = build_policy(
        model, stats, checkpoint, device,
        exec_steps=config["exec_steps"],
        sampler=config["sampler"],
        inference_steps=config["inference_steps"],
        clip_range=None,
    )

    results = []
    max_steps = config["max_steps"]
    env = make_env(max_steps=max_steps)
    try:
        for seed, starts in scenes.items():
            path = directory / f"trajectory_seed_{seed}.npz"
            with np.load(path) as data:
                states = data["states"]
                actions = data["actions"]
                coverage = data["coverages"]
            trajectory = (states, actions, coverage)

            # 用原观察历史重新调用策略，使动作队列、随机数状态与原评估同步。
            scene_index = config["seeds"].index(seed)
            sample_seed = config["sample_seeds"][scene_index]
            policy.reset(seed=sample_seed)
            last_index = max(starts)
            for index in range(last_index + 1):
                raw_action = policy(states[index])
                action = np.clip(raw_action, env.action_space.low, env.action_space.high)
                if not np.allclose(action, actions[index], rtol=0, atol=1e-3):
                    raise ValueError(f"场景 {seed} 第 {index + 1} 步指令不一致，请核对原推理设备")
                if index in starts:
                    row = starts[index]
                    result = compare_start(env, policy, trajectory, row, max_steps)
                    results.append(result)
    finally:
        env.close()
    return results


def describe(label, rows):
    """输入分组名和配对列表，返回当步收益、误伤和第 8 步的结果摘要。"""
    original = 0
    prevented = 0
    harmed = 0
    differences = []
    wins_before = 0
    wins_after = 0
    for row in rows:
        if row["original_drop"]:
            original += 1
            if not row["shorter_drop"]:
                prevented += 1
        elif row["shorter_drop"]:
            harmed += 1

        if row["original_8"] is not None:
            difference = row["shorter_8"] - row["original_8"]
            differences.append(difference)
            wins_before += int(row["original_win_8"])
            wins_after += int(row["shorter_win_8"])

    change = "无完整窗口"
    if differences:
        mean_change = np.mean(differences) * 100
        change = f"{mean_change:+.2f}"
    return (
        f"{label} | {len(rows)} | {original} | {prevented} | {harmed} | "
        f"{len(differences)} | {change} | {wins_before}→{wins_after}"
    )


def main(folder):
    """输入第一阶段接触分析目录，输出同起点的配对表和简报所在目录。"""
    groups = select_starts(folder)
    if not groups:
        raise ValueError("没有符合条件的动作起点")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    results = []
    for directory, scenes in groups.items():
        print("正在复评：", directory.parent.name, device, flush=True)
        model_rows = evaluate_model(directory, scenes, device)
        results.extend(model_rows)

    lines = [
        "分组 | 起点 | 原回落 | 避免 | 新增 | 满8步 | 第8步覆盖率差(百分点) | 8步内成功数(原→缩短)",
        describe("全部", results),
    ]
    # 不同因素分别分组。同一起点会在不同因素的表中出现，不能把各行相加。
    for field in ("location", "contact", "reach_group", "training_seed"):
        subsets = {}
        for row in results:
            value = row[field]
            if value not in subsets:
                subsets[value] = []
            subsets[value].append(row)
        for value, subset in subsets.items():
            lines.append(describe(f"{field}={value}", subset))

    output = create_eval(folder, "paired_intervention")
    save_table(output / "pairs.csv", results)
    brief = "\n".join(lines)
    brief_path = output / "brief.txt"
    brief_path.write_text(brief, encoding="utf-8")
    print(brief)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="接触后同起点的单步缩短实验")
    default_folder = OUTPUTS / "quality_study" / "contact_risk"
    parser.add_argument("--folder", type=Path, default=default_folder)
    args = parser.parse_args()
    output_dir = main(args.folder)
    print("结果目录：", output_dir)
