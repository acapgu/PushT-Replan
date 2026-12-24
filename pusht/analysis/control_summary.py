"""汇总多批闭环记录。只读取已有数据，无需启动仿真或加载网络。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_pairs(folders, methods):
    """
    输入闭环目录列表和所需策略代号，返回按场景、训练种子排序的配对记录。
    配置不同、重复场景或实验未跑完时停止，避免悄悄改变比较范围。
    """
    reference = None
    pairs = {}
    fields = [
        "runs", "epoch", "weights", "exec_steps", "inference_steps",
        "max_steps", "min_coverage", "speed_limit", "previous_drop_limit",
        "drop_limit", "sample_seed_offset",
    ]
    if "F" in methods:
        fields.append("random_probability")

    for folder in folders:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        settings = {key: config[key] for key in fields}
        if reference is None:
            reference = settings
        if reference != settings:
            raise ValueError(f"{folder} 的模型或评估设置不一致")
        if pairs.keys() & set(config["seeds"]):
            raise ValueError(f"{folder} 与之前的场景重复")

        batch = {seed: {} for seed in config["seeds"]}
        with (folder / "episodes.csv").open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                method = row["method"]
                if method not in methods:
                    continue
                seed = int(row["seed"])
                train = int(row["training_seed"])
                if int(row["sample_seed"]) != seed + settings["sample_seed_offset"]:
                    raise ValueError(f"场景 {seed} 采样种子不匹配")
                pair = batch[seed].setdefault(train, {})
                if method in pair:
                    raise ValueError(f"场景 {seed}、训练种子 {train} 重复")
                pair[method] = row
        pairs.update(batch)

    if not pairs:
        raise ValueError("没有可汇总的场景")
    training_seeds = sorted(next(iter(pairs.values())))
    if len(training_seeds) != len(reference["runs"]):
        raise ValueError("训练种子数量与配置不符")
    for seed, scene in pairs.items():
        if sorted(scene) != training_seeds:
            raise ValueError(f"场景 {seed} 缺少训练种子")
        for pair in scene.values():
            if set(pair) != set(methods):
                raise ValueError(f"场景 {seed} 缺少配对策略")
    return pairs


def warning_counts(data, config):
    """输入未干预轨迹和评估设置，返回可选步数、回落数、预警数和命中数。"""
    coverage = data["coverages"].astype(float)
    risk = data["risk"]
    touch = data["touch"]
    steps = drops = warnings = hits = 0

    # 前两步还没有两次覆盖率反馈。用动作执行后的覆盖率标注结果，不能用它判断风险。
    for i in range(2, len(coverage)):
        before = coverage[i - 1]
        previous_drop = coverage[i - 2] - before
        if before < config["min_coverage"] or not touch[i - 1]:
            continue
        if previous_drop >= config["previous_drop_limit"]:
            continue
        steps += 1
        dropped = before - coverage[i] >= config["drop_limit"]
        drops += int(dropped)
        if risk[i]:
            warnings += 1
            hits += int(dropped)
    return np.array([steps, drops, warnings, hits])


def report_warnings(folders):
    """输入闭环目录列表，只统计 A 组。返回汇总计数，避免把干预后的结果当成风险标签。"""
    # 将 A 作为唯一要求的方法，允许纳入没有运行 C 的对照实验。
    read_pairs(folders, ["A"])
    totals = np.zeros(4, dtype=int)
    for folder in folders:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        with (folder / "episodes.csv").open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["method"] != "A":
                    continue
                name = f"{row['training_seed']}_{row['seed']}_A.npz"
                with np.load(folder / name) as data:
                    totals += warning_counts(data, config)

    steps, drops, warnings, hits = totals
    print(f"限定接触阶段共 {steps} 步，明显回落 {drops} 次，预警 {warnings} 次，命中 {hits} 次")
    if drops:
        print(f"召回率 {hits / drops:.2%}")
    if warnings:
        print(f"精确率 {hits / warnings:.2%}")
    return totals


def scene_totals(pairs, method):
    """输入配对记录和策略代号，返回按场景聚合的计数与指标总和。"""
    totals = []
    for seed in sorted(pairs):
        rows = []
        for pair in pairs[seed].values():
            row = pair[method]
            won = int(row["success"] == "True")
            rows.append([
                1, won, float(row["final_coverage"]), float(row["peak_drop"]),
                int(row["drops"]), int(row["near_steps"]), int(row["steps"]),
                int(row["triggers"]), float(row["total_ms"]),
            ])
        totals.append(np.sum(rows, axis=0))
    return np.asarray(totals)


def rates(totals):
    """输入多组汇总计数，每行输出四项百分制指标。无高覆盖步时回落率记为缺失。"""
    episodes, wins, final, gap, drops, near = totals[:, :6].T
    risk = np.full(len(near), np.nan)
    np.divide(drops, near, out=risk, where=near > 0)
    return np.column_stack([wins / episodes, final / episodes, gap / episodes, risk]) * 100


def compare(pairs, methods):
    """
    输入已配对的场景和方法代号，打印两组指标和差值区间。
    同场景内保留所有训练种子，重采样时两组共用相同的场景编号。
    """
    groups = []
    for method in methods:
        data = scene_totals(pairs, method)
        groups.append(data)
        total = data.sum(axis=0)
        episodes, wins, final, gap, drops, near, steps, triggers, elapsed = total
        print(f"{method} 成功 {wins:.0f}/{episodes:.0f}，回落 {drops:.0f}/{near:.0f}，"
              f"触发 {triggers:.0f} 次，平均决策 {elapsed / steps:.2f} ms")

    left, right = groups
    values = rates(np.stack([left.sum(axis=0), right.sum(axis=0)]))
    rng = np.random.default_rng(20261223)
    count = len(pairs)
    differences = []
    # 分批计算，避免场景很多时一次分配过大的数组。
    for _ in range(100):
        indices = rng.integers(count, size=(100, count))
        a = rates(left[indices].sum(axis=1))
        b = rates(right[indices].sum(axis=1))
        differences.append(b - a)
    samples = np.concatenate(differences)
    print(f"共 {count} 个场景，差值为 {methods[1]} 减 {methods[0]}，单位为百分点")
    for i, name in enumerate(["成功率", "最终覆盖率", "峰终差", "高覆盖步回落率"]):
        first, second = values[:, i]
        interval = "区间不可估计"
        if count > 1 and np.isfinite(samples[:, i]).all():
            low, high = np.percentile(samples[:, i], [2.5, 97.5])
            interval = f"95% 区间 [{low:+.2f}, {high:+.2f}]"
        print(f"{name} {first:.2f} → {second:.2f}，差 {second-first:+.2f}，{interval}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按场景配对汇总闭环对照")
    parser.add_argument("folders", nargs="+", type=Path, help="互不重叠的闭环评估目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--warnings-only", action="store_true", help="只用 A 组检查风险预警")
    mode.add_argument("--baseline", choices=["A", "F"], default="A")
    args = parser.parse_args()
    if args.warnings_only:
        report_warnings(args.folders)
    else:
        methods = [args.baseline, "C"]
        pairs = read_pairs(args.folders, methods)
        compare(pairs, methods)
