"""
离线定位干预时机，并用仿真估计从 K 个候选中选优的潜在收益。

在项目根目录运行 python -m pusht.analysis.intervention_window。
这里用已知的回落时刻定位事件，用未来结果选择候选，两者都不能直接用于在线控制。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_policy import build_policy
from pusht.analysis.diagnose_degradation import save_table
from pusht.analysis.paired_intervention import copy_controller, follow_branch, replay_prefix
from pusht.evaluation.inference import load_policy, predict_diffusion_actions
from pusht.evaluation.rollout import make_env
from pusht.experiments import OUTPUTS, PROJECT_DIR, create_eval


# t 是发生回落的动作下标。提前量为 0 表示在执行动作 t 之前干预。
LEADS = (8, 4, 3, 2, 1, 0)
AFTER = 8


def read_scenes(folder):
    """
    输入第一阶段的结果目录，输出按模型和场景分组的动作记录。
    使用所有达到 80% 的动作，避免只研究上一轮速度规则命中的少数回落。
    """
    models = {}
    path = folder / "steps.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if int(row["epoch"]) != 18 or "flow_unet" not in row["eval_dir"]:
                continue
            if int(row["shift"]) != 0 or float(row["noise"]) != 0:
                continue

            directory = PROJECT_DIR / row["eval_dir"]
            if directory not in models:
                models[directory] = {}
            scenes = models[directory]
            seed = int(row["seed"])
            if seed not in scenes:
                scenes[seed] = []
            row["index"] = int(row["step"]) - 1
            scenes[seed].append(row)
    return models


def select_events(scenes, max_steps):
    """
    输入一个模型的逐场景记录和步数上限，返回回落事件与当步未明显回落的参考点。
    所有提前量共用同一批事件。参考点优先匹配接触历史、覆盖率区间和段内位置。
    """
    events = []
    controls = []
    for rows in scenes.values():
        # 1. 相邻明显回落间隔不超过 8 步时归为一簇，只取第一次。
        drops = []
        for row in rows:
            if row["degraded"] == "True":
                drops.append(row["index"])
        drops.sort()
        first_drops = set()
        previous = None
        for index in drops:
            if previous is None or index - previous > AFTER:
                first_drops.add(index)
            previous = index

        # 2. 最早的起点也要有已知的执行前覆盖率。结束边界按环境预算判断，
        # 不按实际轨迹长度判断，否则会排除提前成功的正常场景。
        for row in rows:
            index = row["index"]
            earliest_start = index - max(LEADS)
            last_step = index + AFTER
            if earliest_start < 1 or last_step >= max_steps:
                continue
            if index in first_drops:
                events.append(row)
            elif row["degraded"] == "False":
                controls.append(row)

    # 3. 每个事件最多选一个参考点。只按当前及过去的信息匹配，
    # 除了要求参考点当步未明显回落，不要求它未来一定成功。
    matched = []
    for event in events:
        best = None
        best_distance = None
        for row in controls:
            if row["contact"] != event["contact"] or row["band"] != event["band"]:
                continue
            # 参考点取自另一个初始场景。它是辅助参照，真正的配对是同起点的四种方案。
            if row["seed"] == event["seed"]:
                continue
            position_gap = abs(int(row["position"]) - int(event["position"]))
            coverage_gap = abs(float(row["before"]) - float(event["before"]))
            distance = (position_gap, coverage_gap)
            if best is None or distance < best_distance:
                best = row
                best_distance = distance
        if best is not None:
            matched.append(best)
            controls.remove(best)
    return events, matched


def new_plan(policy, seed):
    """
    输入已读取当前观察的控制器和候选专用随机种子。
    返回新控制器与首个动作。后续规划仍用原来的随机数状态。
    """
    branch = copy_controller(policy)
    # 当前帧已在历史队列中，直接使用两帧观察，避免把当前帧重复送入控制器。
    observations = np.stack(branch.obs_history, axis=0)
    generator = torch.Generator(device=branch.device)
    generator.manual_seed(seed)
    actions = predict_diffusion_actions(
        branch.noise_net,
        branch.stats,
        branch.scheduler,
        observations,
        branch.device,
        generator=generator,
        inference_steps=branch.inference_steps,
    )

    # 取与原评估相同的执行窗口。新计划替换整个剩余队列。
    start = branch.exec_start
    end = start + branch.exec_steps
    branch.action_queue.clear()
    branch.action_queue.extend(actions[start:end])
    first_action = branch.action_queue.popleft()
    return branch, first_action


def compare_at(env, policy, trajectory, event, lead, args):
    """
    对一个指定时刻执行原计划、缩短一步和多个新计划，返回各分支结果列表。
    第一个新计划同时是单次重规划基线，便于分离重规划本身和多候选选优的收益。
    """
    states, actions, coverage, touch = trajectory
    seed = int(event["seed"])
    anchor = event["index"]
    index = anchor - lead
    # 例如在第 159 步干预、第 161 步回落，统一观察到第 169 步，含首尾共 11 步。
    window = lead + 1 + AFTER
    horizon = window
    if args.full:
        horizon = env.spec.max_episode_steps - index

    position = states[index, :2]
    original = actions[index]
    displacement = original - position
    shorter = position + 0.5 * displacement
    branches = [("original", policy, original), ("half", policy, shorter)]

    # K 个候选包含原计划和 K-1 条新计划。缩短一步作为独立对照，不参与选优。
    sample_seed = int(event["sample_seed"])
    for number in range(1, args.k):
        # 同一起点的不同候选使用固定且不同的噪声。增加 K 不改变之前的候选。
        candidate_seed = sample_seed * 1000000 + index * 1000 + number
        branch, target = new_plan(policy, candidate_seed)
        branches.append((f"new_{number}", branch, target))

    # 提前干预时有可能还没接触物块，或者覆盖率还不到 80%。记录当时能看到的信息。
    before = float(coverage[index - 1])
    block_position = policy.exec_steps - len(policy.action_queue)
    results = []
    for name, branch, target in branches:
        # 每次从初始状态按原动作重放到干预前，恢复接触历史和物块速度。
        replay_prefix(env, seed, states, actions, index)
        target = np.clip(target, env.action_space.low, env.action_space.high)
        values, won = follow_branch(env, branch, target, horizon)
        if len(values) != horizon:
            raise ValueError("分支提前结束，无法做等长比较")

        if name == "original":
            reference = coverage[index:index + window]
            actual = values[:len(reference)]
            if not np.allclose(actual, reference, rtol=0, atol=1e-5):
                raise ValueError(f"场景 {seed} 第 {index + 1} 步原轨迹无法重现")

        # 成功后环境立即结束，follow_branch 会将成功时的覆盖率保持到统一终点。
        endpoint = values[window - 1]
        result = {
            "training_seed": event["training_seed"],
            "seed": seed,
            "anchor_step": anchor + 1,
            "lead": lead,
            "start_step": index + 1,
            "position": block_position,
            "before": before,
            "previous_touch": bool(touch[index - 1]),
            "first_target_x": float(target[0]),
            "first_target_y": float(target[1]),
            "method": name,
            "coverage_at_t": values[lead],
            "coverage_at_end": endpoint,
            "success_at_end": endpoint > env.unwrapped.success_threshold,
            "full_success": None,
        }
        if args.full:
            result["full_success"] = won
        results.append(result)

    # 理想选择器只能看到统一终点的结果。即使跑完整局，也不使用整局成败来选动作。
    best = results[0]
    for candidate in results[2:]:
        if candidate["coverage_at_end"] > best["coverage_at_end"]:
            best = candidate
    for result in results:
        result["selected"] = result is best
        result["gain"] = result["coverage_at_end"] - results[0]["coverage_at_end"]
    return results


def evaluate_scene(env, policy, directory, seed, anchors, args):
    """沿原轨迹恢复策略历史，每到一个干预起点就分支，返回此场景的全部对照记录。"""
    path = directory / f"trajectory_seed_{seed}.npz"
    with np.load(path) as data:
        states = data["states"]
        actions = data["actions"]
        coverage = data["coverages"]
        touch = data["touch"]
    trajectory = (states, actions, coverage, touch)

    starts = {}
    for group, event in anchors:
        for lead in LEADS:
            index = event["index"] - lead
            if index not in starts:
                starts[index] = []
            starts[index].append((group, event, lead))

    records = []
    sample_seed = int(anchors[0][1]["sample_seed"])
    policy.reset(seed=sample_seed)
    last_index = max(starts)
    for index in range(last_index + 1):
        raw_action = policy(states[index])
        action = np.clip(raw_action, env.action_space.low, env.action_space.high)
        if not np.allclose(action, actions[index], rtol=0, atol=1e-3):
            raise ValueError(f"场景 {seed} 的第 {index + 1} 步与原指令不符，请检查权重和设备")

        if index not in starts:
            continue
        for group, event, lead in starts[index]:
            rows = compare_at(env, policy, trajectory, event, lead, args)
            for row in rows:
                row["group"] = group
                records.append(row)
    return records


def evaluate_model(directory, scenes, args, device, output):
    """
    输入模型评估目录、场景记录、运行参数、设备和结果目录。
    每完成一个场景就保存进度，最后返回该模型的全部分支记录（字典列表）。
    """
    with (directory / "evaluation_config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    events, controls = select_events(scenes, config["max_steps"])
    if args.quick:
        events = events[:1]
        controls = controls[:1]

    selected = {}
    for group, rows in [("回落", events), ("正常", controls)]:
        for row in rows:
            seed = int(row["seed"])
            if seed not in selected:
                selected[seed] = []
            selected[seed].append((group, row))

    print(directory.parent.name, "回落事件", len(events), "正常参考点", len(controls), flush=True)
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
    # 中途退出时保留已完成的场景。只有整个模型跑完，才生成正式的 CSV。
    model_name = directory.parent.name
    progress_path = output / f"{model_name}.partial.csv"
    temp_path = output / f"{model_name}.tmp"
    results = []
    env = make_env(max_steps=config["max_steps"])
    try:
        for seed, anchors in selected.items():
            rows = evaluate_scene(env, policy, directory, seed, anchors, args)
            results.extend(rows)

            # 先写临时文件，再替换上一次进度，避免写入中断时损坏已有结果。
            save_table(temp_path, results)
            temp_path.replace(progress_path)
            print(f"  场景 {seed} 完成，累计 {len(results)} 条分支", flush=True)
    finally:
        env.close()
    if results:
        progress_path.replace(output / f"{model_name}.csv")
    return results


def summarize(records, args):
    """按事件类型和提前量汇总，输出相对于原计划的覆盖率差和成功数。"""
    lines = [f"K={args.k}，覆盖率差单位为百分点，比较终点为 t+{AFTER}。"]
    lines.append("组别 | 提前步数 | 起点 | 缩短差 | 重规划差 | 理想差 | 成功数(原/缩短/重规划/理想)")
    for group in ("回落", "正常"):
        for lead in LEADS:
            methods = {"original": [], "half": [], "new_1": [], "oracle": []}
            for row in records:
                if row["group"] != group or row["lead"] != lead:
                    continue
                name = row["method"]
                if name in methods:
                    methods[name].append(row)
                if row["selected"]:
                    methods["oracle"].append(row)

            count = len(methods["original"])
            if count == 0:
                continue
            fields = [group, str(lead), str(count)]
            wins = []
            full_wins = []
            for name, rows in methods.items():
                gain = 0.0
                successes = 0
                full_successes = 0
                for row in rows:
                    gain += row["gain"]
                    if row["success_at_end"]:
                        successes += 1
                    if row["full_success"]:
                        full_successes += 1
                if name != "original":
                    mean_gain = 100 * gain / count
                    fields.append(f"{mean_gain:+.2f}")
                wins.append(str(successes))
                full_wins.append(str(full_successes))

            fields.append("/".join(wins))
            if args.full:
                fields.append("整局 " + "/".join(full_wins))
            lines.append(" | ".join(fields))
    return "\n".join(lines)


def main(args):
    """输入命令行设置，分模型保存中间结果，最后写入完整分支表和简报。"""
    if not 2 <= args.k <= 999:
        raise ValueError("候选数 K 至少为 2，最多为 999")
    models = read_scenes(args.folder)
    if not models:
        raise ValueError("找不到第 18 轮流匹配原标签组，请检查第一阶段的目录")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    output = create_eval(args.folder, "intervention_window")
    print("结果目录：", output, flush=True)
    records = []
    for directory, scenes in models.items():
        rows = evaluate_model(directory, scenes, args, device, output)
        records.extend(rows)

    if not records:
        raise ValueError("没有满足时间窗口要求的起点")
    save_table(output / "branches.csv", records)
    brief = summarize(records, args)
    brief_path = output / "brief.txt"
    brief_path.write_text(brief, encoding="utf-8")
    print(brief)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比较干预时间和多候选选优的潜在收益")
    default_folder = OUTPUTS / "quality_study" / "degradation"
    parser.add_argument("--folder", type=Path, default=default_folder)
    parser.add_argument("--k", type=int, default=4, help="包含原计划在内的候选总数")
    parser.add_argument("--quick", action="store_true", help="每个模型最多取一个回落和一个参考点")
    parser.add_argument("--full", action="store_true", help="额外运行至整局结束，耗时较长")
    args = parser.parse_args()
    main(args)
