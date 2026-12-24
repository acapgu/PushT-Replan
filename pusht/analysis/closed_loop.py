"""
在项目根目录运行 python -m pusht.analysis.closed_loop --runs 01_flow_unet_ema --quick 检查流程。
默认比较 A–D，加入 --ungated 后额外运行每步都生成三个新计划的 E 组。
使用 --random-control 在新场景只比较 A、C、F，检验风险判断能否优于随机触发。
使用 --geometry 在另一批新场景比较 A 与 G，验证流匹配接几何精调的整局表现。
"""

import argparse
import json

import numpy as np
import torch

from evaluate_policy import build_policy
from pusht.analysis.diagnose_degradation import DROP_LIMIT, MIN_COVERAGE, save_table
from pusht.analysis.risk_control import (
    METHODS,
    PREVIOUS_DROP_LIMIT,
    RANDOM_PROBABILITY,
    SPEED_LIMIT,
    RiskController,
)
from pusht.evaluation.inference import load_policy
from pusht.evaluation.geometry_finish import HANDOVER
from pusht.evaluation.rollout import make_env, run_episode, state_from_info
from pusht.experiments import OUTPUTS, create_eval


MAX_STEPS = 300


def load_controller(run, device):
    """输入训练目录名和设备，返回校验后的流匹配控制器和训练种子。"""
    path = OUTPUTS / run / "last_model.pt"
    model, stats, checkpoint = load_policy(path, device, weights="ema")
    training = checkpoint["training_config"]
    if checkpoint["epoch"] != 18 or stats["policy_type"] != "flow_unet":
        raise ValueError(f"{path} 不是第 18 轮流匹配模型")
    if training["action_shift"] != 0 or training["action_noise_std"] != 0:
        raise ValueError(f"{path} 使用了扰动标签")

    policy, _ = build_policy(
        model, stats, checkpoint, device,
        exec_steps=8, sampler="flow", inference_steps=10, clip_range=None,
    )
    return policy, training["seed"]


def evaluate_episode(env, policy, method, training_seed, seed, sample_seed):
    """
    输入环境、模型控制器、实验组和三个种子，完整运行一局。
    返回单局统计字典和逐步轨迹。触发选优后可能保留原计划，因此单独记录实际选择。
    """
    control = RiskController(policy, method, sample_seed, env.action_space, training_seed)
    summary, trajectory, _ = run_episode(
        env, control, seed, after_step=control.observe,
    )
    trajectory["eligible"] = np.asarray(control.eligible)
    trajectory["risk"] = np.asarray(control.risks)
    trajectory["triggered"] = np.asarray(control.triggered)
    trajectory["choice"] = np.asarray(control.choices)
    trajectory["decision_ms"] = np.asarray(control.decision_ms)

    # 从第二步开始才有执行前覆盖率。分母也要保存，以免少进高覆盖区被误认为更稳。
    coverage = trajectory["coverages"]
    near_steps = 0
    drops = 0
    for index in range(1, len(coverage)):
        before = float(coverage[index - 1])
        if before < MIN_COVERAGE:
            continue
        near_steps += 1
        if before - float(coverage[index]) >= DROP_LIMIT:
            drops += 1

    summary["method"] = method
    summary["training_seed"] = training_seed
    summary["sample_seed"] = sample_seed
    summary["peak_drop"] = summary["max_coverage"] - summary["final_coverage"]
    summary["near_steps"] = near_steps
    summary["drops"] = drops
    summary["eligible_steps"] = sum(control.eligible)
    summary["risks"] = sum(control.risks)
    summary["triggers"] = sum(control.triggered)
    summary["changes"] = int(np.count_nonzero(trajectory["choice"]))
    summary["total_ms"] = sum(control.decision_ms)
    summary["over_100ms"] = int(np.count_nonzero(trajectory["decision_ms"] > 100))
    if method == "G":
        summary["strokes"] = control.finish.strokes
    else:
        summary["strokes"] = 0
    return summary, trajectory


def ratio(numerator, denominator):
    """输入分子与分母，返回百分比文本。无样本时用横线表示。"""
    if denominator == 0:
        return "—"
    return f"{numerator / denominator:.2%}"


def compare_timing(records):
    """
    输入 A、C、F 的单局记录，输出触发频率和 C 相对 F 的配对结果文本。
    触发次数按各组自己的轨迹统计。两组一旦走向不同状态，就不能再逐步配对。
    """
    lines = [
        "",
        f"F 在高覆盖接触阶段的固定抽签概率为 {RANDOM_PROBABILITY:.2%}。",
        "组别 | 触发/可选步 | 条件触发率 | 触发过的局数 | 每局次数中位数 | 每局最多次数",
    ]
    pairs = {}
    for method in ("C", "F"):
        counts = []
        eligible_steps = 0
        for row in records:
            if row["method"] != method:
                continue
            key = (row["training_seed"], row["seed"], row["sample_seed"])
            if key not in pairs:
                pairs[key] = {}
            pairs[key][method] = row
            counts.append(row["triggers"])
            eligible_steps += row["eligible_steps"]

        total = sum(counts)
        rate = ratio(total, eligible_steps)
        active = np.count_nonzero(counts)
        median = np.median(counts)
        lines.append(
            f"{method} | {total}/{eligible_steps} | {rate} | "
            f"{active}/{len(counts)} | {median:.1f} | {max(counts)}"
        )

    lines.append("训练种子 | C 对 F 新增/丢失成功 | 最终覆盖率差 | 峰终差变化（均为百分点）")
    groups = {"全部": []}
    for key, pair in pairs.items():
        training_seed = key[0]
        if training_seed not in groups:
            groups[training_seed] = []
        groups[training_seed].append(pair)
        groups["全部"].append(pair)

    for label, group in groups.items():
        gained = 0
        lost = 0
        coverage_diffs = []
        gap_diffs = []
        for pair in group:
            c = pair["C"]
            f = pair["F"]
            if c["success"] and not f["success"]:
                gained += 1
            if f["success"] and not c["success"]:
                lost += 1
            coverage_diffs.append(c["final_coverage"] - f["final_coverage"])
            gap_diffs.append(c["peak_drop"] - f["peak_drop"])

        coverage_change = 100 * np.mean(coverage_diffs)
        gap_change = 100 * np.mean(gap_diffs)
        lines.append(f"{label} | {gained}/{lost} | {coverage_change:+.2f} | {gap_change:+.2f}")
    return "\n".join(lines)


def summarize(records, methods):
    """输入单局记录和组名列表，输出全场汇总及相对 A 组的配对成功变化文本。"""
    baseline = {}
    for row in records:
        if row["method"] == "A":
            key = (row["training_seed"], row["seed"])
            baseline[key] = row["success"]

    lines = [
        "组别 | 成功 | 新增/丢失成功 | 最终覆盖 | 峰终差(百分点) | 回落/高覆盖步 | 触发率 | 改动率 | 毫秒/步 | 超100ms | 成功平均步数"
    ]
    for method in methods:
        rows = [row for row in records if row["method"] == method]
        wins = []
        gained = 0
        lost = 0
        for row in rows:
            key = (row["training_seed"], row["seed"])
            if row["success"]:
                wins.append(row["steps"])
                if not baseline[key]:
                    gained += 1
            elif baseline[key]:
                lost += 1

        steps = sum(row["steps"] for row in rows)
        final = np.mean([row["final_coverage"] for row in rows])
        gap = np.mean([row["peak_drop"] for row in rows])
        near = sum(row["near_steps"] for row in rows)
        drops = sum(row["drops"] for row in rows)
        triggers = sum(row["triggers"] for row in rows)
        changes = sum(row["changes"] for row in rows)
        elapsed = sum(row["total_ms"] for row in rows)
        slow = sum(row["over_100ms"] for row in rows)
        win_steps = "—"
        if wins:
            win_steps = f"{np.mean(wins):.1f}"
        fields = [
            method + " " + METHODS[method],
            f"{len(wins)}/{len(rows)}",
            f"{gained}/{lost}",
            f"{final:.2%}",
            f"{gap * 100:.2f}",
            f"{drops}/{near}",
            ratio(triggers, steps),
            ratio(changes, steps),
            f"{elapsed / steps:.2f}",
            ratio(slow, steps),
            win_steps,
        ]
        lines.append(" | ".join(fields))
    if "F" in methods:
        lines.append(compare_timing(records))
    if "G" in methods:
        switched = []
        for row in records:
            if row["method"] == "G" and row["triggers"]:
                switched.append(row)
        completed = sum(row["success"] for row in switched)
        lines.append(f"G 达到 {HANDOVER:.0%} 后接管 {len(switched)} 局，其中成功 {completed} 局。")
        lines.append("G 的触发率只计首次接管，改动率为几何控制步数占比。")
    return "\n".join(lines)


def main(args):
    """输入命令行配置，逐场配对运行并保存轨迹、统计表和简报，返回本次输出目录。"""
    runs = args.runs
    first_seed = 6000
    methods = ["A", "B", "C", "D"]
    if args.geometry:
        first_seed = 10000
        methods = ["A", "G"]
    elif args.random_control:
        first_seed = 8000
        methods = ["A", "C", "F"]
    elif args.ungated:
        methods.append("E")

    if args.start_seed is not None:
        first_seed = args.start_seed
    seeds = list(range(first_seed, first_seed + args.episodes))
    if args.quick:
        # 用旧场景做流程检查，不消耗正式测试场景。
        runs = args.runs[:1]
        seeds = [4002]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = create_eval(OUTPUTS, "closed_loop")
    print("结果目录：", output, device, flush=True)
    config = {
        "runs": runs, "methods": methods, "quick": args.quick,
        "seeds": seeds, "sample_seed_offset": 1000, "device": str(device),
        "epoch": 18, "weights": "ema", "exec_steps": 8, "inference_steps": 10,
        "max_steps": MAX_STEPS, "min_coverage": MIN_COVERAGE, "drop_limit": DROP_LIMIT,
        "speed_limit": SPEED_LIMIT, "previous_drop_limit": PREVIOUS_DROP_LIMIT,
    }
    if args.geometry:
        config["handover"] = HANDOVER
        config["geometry_control"] = "Push-T contact planning and inverse PD control"
    if args.random_control:
        config["random_probability"] = RANDOM_PROBABILITY
        config["trigger_rng"] = "numpy.default_rng([training_seed, sample_seed])"
        config["eligible_rule"] = "two previous steps, coverage >= min_coverage, previous touch"
    with (output / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    records = []
    env = make_env(max_steps=MAX_STEPS)
    seen_seeds = set()
    try:
        for run in runs:
            policy, training_seed = load_controller(run, device)
            # 轨迹文件按训练种子和场景编号命名，重复种子会覆盖之前的记录。
            if training_seed in seen_seeds:
                raise ValueError(f"训练种子 {training_seed} 重复，请分开评估")
            seen_seeds.add(training_seed)
            # 预热两次。每组开始时都会重新设置采样种子并清空动作队列。
            _, info = env.reset(seed=seeds[0])
            for _ in range(2):
                policy.reset(seed=0)
                policy(state_from_info(info))

            for seed in seeds:
                sample_seed = seed + 1000
                for method in methods:
                    row, trajectory = evaluate_episode(
                        env, policy, method, training_seed, seed, sample_seed,
                    )
                    name = f"{training_seed}_{seed}_{method}.npz"
                    np.savez(output / name, **trajectory)
                    records.append(row)
                    # 每局落盘，长实验中断也可查看已跑完的配对。
                    temp = output / "episodes.tmp"
                    save_table(temp, records)
                    temp.replace(output / "episodes.csv")
                    print(run, seed, method, "成功", row["success"],
                          "触发", row["triggers"], "改动", row["changes"], flush=True)
    finally:
        env.close()

    brief = summarize(records, methods)
    (output / "brief.txt").write_text(brief, encoding="utf-8")
    print(brief)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="闭环验证接触风险门控和多候选选优")
    parser.add_argument(
        "--runs", nargs="+", required=True,
        help="outputs 下的流匹配训练目录名，每个训练种子只选一个模型",
    )
    parser.add_argument("--quick", action="store_true", help="仅用第一个模型复查旧场景 4002")
    parser.add_argument("--episodes", type=int, default=20, help="每个模型的场景数")
    parser.add_argument("--start-seed", type=int, help="指定首个场景，采样种子仍为场景号加 1000")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ungated", action="store_true", help="加入每步四选一的 E 组，耗时较长")
    mode.add_argument("--random-control", action="store_true", help="从场景 8000 开始比较 A、C、F")
    mode.add_argument("--geometry", action="store_true", help="从场景 10000 开始比较 A、G")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("场景数必须为正数")
    if args.start_seed is not None and (args.start_seed < 0 or args.quick):
        parser.error("首个场景必须非负，且不能与固定场景的 --quick 同用")
    main(args)
