"""
研究示范动作的质量如何影响闭环控制。建议从 run_study 开始读。

1. run_study 安排训练和评估，每个训练种子都有一组原标签对照。
2. paired_result 比较同一训练种子下的两组模型。
3. summarize_repeats 汇总多个训练种子的结果。
4. save_comparison 把单次对照、场景明细、跨种子汇总分别写入三张表。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_policy import main as evaluate_policy
from pusht.experiments import OUTPUTS, create_eval
from pusht.evaluation.metrics import outcome_counts
from train_unet import main as train_policy


def run_study(
    method,
    epochs,
    seeds,
    shifts,
    noise,
    episodes,
    start_seed,
    inference_steps,
    sample_start=None,
    runs=None,
    compare_epoch=None,
):
    """
    按相同的训练和评估条件，比较原标签、时间错位和坐标抖动对模型的影响。

    输入：
        method 选 diffusion 或 flow，epochs 是训练总轮次，seeds 是训练种子列表。
        shifts 是错位帧数列表，noise 是坐标噪声标准差列表，单位为像素。
        episodes 和 start_seed 决定场景数量和起始编号，sample_start 决定采样种子。
        inference_steps 指定每次规划调用网络的次数。
        runs 可传已有训练目录名，第一项为原标签组。compare_epoch 可指定额外比较的轮次。

    输出：对照表 comparison.csv 的路径，同目录还会保存 episodes.csv 和 effects.csv。
    """
    # 1. 先检查参数，避免训练结束后才发现实验设置有误。
    if epochs < 1 or episodes < 1 or start_seed < 0 or inference_steps < 1:
        raise ValueError("请检查轮次、场景数、起始场景和推理步数")
    if sample_start is not None and sample_start < 0:
        raise ValueError("采样种子必须非负")
    if method == "diffusion" and inference_steps > 100:
        raise ValueError("扩散推理步数不能超过 100")

    # 2. 默认只评估末轮。指定中间轮次后，两次评估使用同一次训练的不同存档。
    checkpoints = ["last"]
    if compare_epoch is not None:
        if compare_epoch < 1:
            raise ValueError("比较轮次应为正数")
        if not runs and compare_epoch >= epochs:
            raise ValueError("比较轮次必须小于训练总轮次")
        checkpoints = [compare_epoch, "last"]

    if method == "flow":
        sampler = "flow"
    else:
        sampler = "ddim"

    # 3. 一次只改变一个因素。例如 shifts=[1]、noise=[8] 时，
    # 三组的 (错位帧数, 抖动标准差) 分别为 (0, 0)、(1, 0)、(0, 8)。
    settings = [(0, 0.0)]
    for shift in shifts:
        if shift == 0:
            raise ValueError("默认已有原标签组，错位量应非零")
        settings.append((shift, 0.0))

    for std in noise:
        if std <= 0 or not np.isfinite(std):
            raise ValueError("噪声标准差应为正的有限数")
        settings.append((0, std))

    # 4. 已有模型只需复评一次。新训练时，每个种子都要训练一整组模型。
    if runs:
        groups = evaluate_group(
            runs, checkpoints, sampler, inference_steps,
            episodes, start_seed, sample_start,
        )
        return save_comparison(groups)

    for items in (seeds, shifts, noise):
        unique_items = set(items)
        if len(items) != len(unique_items):
            raise ValueError("训练种子、错位量和噪声强度各自都不能重复")

    groups = []
    for seed in seeds:
        run_names = []
        for shift, std in settings:
            run_dir = train_policy(
                method=method,
                epochs=epochs,
                seed=seed,
                ema_decay=0.995,
                save_epoch=compare_epoch,
                action_shift=shift,
                action_noise_std=std,
            )
            run_names.append(run_dir.name)

        # 例如指定 compare_epoch=12 时，先比较各模型的第 12 轮，再比较各模型的末轮。
        seed_groups = evaluate_group(
            run_names, checkpoints, sampler, inference_steps,
            episodes, start_seed, sample_start,
        )
        groups.extend(seed_groups)

    # 5. 训练和评估全部完成后，统一汇总。
    return save_comparison(groups)


def evaluate_group(
    run_names, checkpoints, sampler, inference_steps,
    episodes, start_seed, sample_start,
):
    """
    让同一个训练种子下的各组模型在相同场景上执行动作。

    输入：训练目录名列表、待评估的轮次列表、采样器、推理步数和场景设置。
    输出：按轮次分组的评估目录列表，每组第一个目录对应原标签模型。
    """
    groups = []
    for checkpoint in checkpoints:
        folders = []
        for name in run_names:
            # 所有组都使用 EMA 权重。每次生成动作后执行 8 步，再读取新观察。
            folder = evaluate_policy(
                run_name=name,
                checkpoint_name=checkpoint,
                weights="ema",
                sampler=sampler,
                inference_steps=inference_steps,
                exec_steps=8,
                episodes=episodes,
                start_seed=start_seed,
                sample_start=sample_start,
                no_gif=True,
            )
            folders.append(folder)
        groups.append(folders)
    return groups


def read_eval(folder):
    """
    读取一组模型的评估记录，检查场景是否全部跑完且顺序正确。

    输入：evaluate_policy.py 生成的评估目录 Path。
    输出：评估配置字典、整组指标字典、按场景排列的记录列表。CSV 中的值是字符串。
    """
    # 1. 每次评估都会保存配置、汇总结果和逐场景明细。
    config_path = folder / "evaluation_config.json"
    metrics_path = folder / "metrics.json"
    summary_path = folder / "summary.csv"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    with metrics_path.open(encoding="utf-8") as file:
        metrics = json.load(file)
    with summary_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    # 2. 先检查数量，再逐行核对种子。这样两个目录里的同一行才能直接比较。
    scene_seeds = config["seeds"]
    sample_seeds = config["sample_seeds"]
    row_count = len(rows)
    if row_count != len(scene_seeds) or row_count != len(sample_seeds):
        raise ValueError(f"{folder} 的场景或采样种子记录不完整")
    if row_count != metrics["episodes"]:
        raise ValueError(f"{folder} 的场景明细和汇总数量不一致")

    for index, row in enumerate(rows):
        scene_seed = int(row["seed"])
        sample_seed = int(row["sample_seed"])
        if scene_seed != scene_seeds[index] or sample_seed != sample_seeds[index]:
            raise ValueError(f"{folder} 的第 {index + 1} 条记录与评估种子不一致")

    return config, metrics, rows


def scheduler_settings(config):
    """输入评估配置，返回用于比较的扩散调度参数。流匹配没有调度器，返回空字典。"""
    params = config["scheduler_config"]
    settings = {}
    if params is None:
        return settings

    # 下划线开头的是库的内部记录，例如默认参数名的列表，顺序变化不影响采样。
    for name, value in params.items():
        if not name.startswith("_"):
            settings[name] = value
    return settings


def check_pair(base, config):
    """
    输入原标签组和待比较组的评估配置字典，检查两组能否公平比较。
    检查通过时无返回值，否则指出不一致的设置。
    """
    # 1. 检查两组模型是否在相同场景、相同轮次和相同执行条件下评估。
    eval_keys = [
        "seeds", "sample_seeds", "max_steps", "policy_type", "weights", "epoch",
        "exec_start", "exec_steps", "sampler", "inference_steps", "success_threshold",
        "obs_horizon", "act_horizon", "control_hz", "clip_actions", "gym_pusht_version",
    ]
    for key in eval_keys:
        if base[key] != config[key]:
            raise ValueError(f"两组的 {key} 不一致")

    base_scheduler = scheduler_settings(base)
    test_scheduler = scheduler_settings(config)
    if base_scheduler != test_scheduler:
        raise ValueError("两组的扩散调度器设置不一致")

    # 2. 第一组必须是原标签组，后面的差值均以它为参照。
    base_train = base["training_config"]
    test_train = config["training_config"]
    if base_train["action_shift"] or base_train["action_noise_std"]:
        raise ValueError("第一组应为无扰动对照")

    # 3. 两组允许有不同的动作扰动。额外保存中间权重也不会改变训练计算。
    train_keys = set(base_train)
    train_keys.update(test_train)
    for key in train_keys:
        if key in ("action_noise_std", "action_shift", "save_epoch"):
            continue
        if base_train.get(key) != test_train.get(key):
            raise ValueError(f"两组的训练参数 {key} 不一致")


def resample_interval(differences):
    """
    通过反复抽取场景，估计平均差值的 95% 区间。

    输入：每个场景的配对差值，形状为 (场景数,) 或 (场景数, 指标数)。
    输出：区间下限与上限。多项指标一起传入时，每项指标都有自己的上下限。
    """
    # 1. 假设共有 20 个场景。每次从这 20 个场景中有放回地抽 20 个，共抽 2000 次。
    # 先计算同一场景两组的差值，再抽取差值，可以始终保持两组场景一一对应。
    scene_count = len(differences)
    rng = np.random.default_rng(42)
    indices = rng.integers(scene_count, size=(2000, scene_count))

    # 2. 对每次抽到的场景求平均。axis=1 对应每次抽出的 20 个场景。
    sampled_differences = differences[indices]
    sampled_means = sampled_differences.mean(axis=1)

    # 3. 沿 2000 次抽样结果取第 2.5 和第 97.5 百分位，中间保留 95%。
    low, high = np.percentile(sampled_means, [2.5, 97.5], axis=0)
    return low, high


def paired_result(clean_dir, test_dir):
    """
    输入原标签组和待比较组的两个评估目录，返回 comparison.csv 的一行数据。
    每个指标的差值均为待比较组减去原标签组，正负号表示变化方向。
    """
    base, _, base_rows = read_eval(clean_dir)
    config, metrics, rows = read_eval(test_dir)
    check_pair(base, config)

    # 1. 保存模型设置和实际结果。用相对路径，方便在其他电脑上阅读结果表。
    train = config["training_config"]
    run_name = test_dir.parent.name
    relative_path = Path("outputs") / run_name / test_dir.name
    result = {
        "policy": config["policy_type"],
        "epoch": config["epoch"],
        "sampler": config["sampler"],
        "inference_steps": config["inference_steps"],
        "training_seed": train["seed"],
        "shift_frames": train["action_shift"],
        "noise_std_px": train["action_noise_std"],
        "eval_dir": relative_path.as_posix(),
        "episodes": len(rows),
    }
    counts = outcome_counts(rows)
    result.update(counts)
    result["success_rate"] = metrics["success_rate"]
    result["mean_max_coverage"] = metrics["mean_max_coverage"]
    result["mean_final_coverage"] = metrics["mean_final_coverage"]
    result["mean_coverage_drop"] = metrics["mean_coverage_drop"]
    result["plan_ms_p95"] = metrics["plan_ms_p95"]

    # 2. 同一行对应同一场景和采样种子。先逐场相减，再计算平均差值和区间。
    for name in ("max_coverage", "final_coverage", "coverage_drop"):
        differences = []
        for index, row in enumerate(rows):
            original_value = float(base_rows[index][name])
            test_value = float(row[name])
            differences.append(test_value - original_value)

        differences = np.array(differences)
        low, high = resample_interval(differences)
        result[name + "_delta"] = float(differences.mean())
        result[name + "_low"] = float(low)
        result[name + "_high"] = float(high)

    return result


def group_episodes(episodes):
    """
    将 episodes.csv 的逐场景记录按实验设置、标签质量和种子分组。
    输出：三层字典，依次查找这三个条件后能取到一场评估的四个指标。
    """
    experiments = {}
    for row in episodes:
        # 1. 先按模型和推理设置分组。例如第 12 轮和第 18 轮分开统计。
        policy = row["policy"]
        epoch = int(row["epoch"])
        sampler = row["sampler"]
        steps = int(row["inference_steps"])
        setting = (policy, epoch, sampler, steps)
        if setting not in experiments:
            experiments[setting] = {}
        conditions = experiments[setting]

        # 2. 再按标签质量分组。(0, 0.0) 是原标签组，(1, 0.0) 是错位一帧组。
        shift = int(row["shift_frames"])
        noise = float(row["noise_std_px"])
        quality = (shift, noise)
        if quality not in conditions:
            conditions[quality] = {}
        records = conditions[quality]

        # 3. 三个种子分别决定初始场景、训练出的模型和推理采样时的随机噪声。
        scene_seed = int(row["seed"])
        train_seed = int(row["training_seed"])
        sample_seed = int(row["sample_seed"])
        case = (scene_seed, train_seed, sample_seed)
        if case in records:
            raise ValueError(f"同一条件下出现重复的场景、训练和采样种子 {case}")

        # 4. 每场按固定顺序保存四个数。成功记 1，失败记 0，平均值就是成功率。
        success = row["success"] in (True, "True")
        records[case] = [
            float(success),
            float(row["max_coverage"]),
            float(row["final_coverage"]),
            float(row["coverage_drop"]),
        ]

    return experiments


def group_scene_cases(base_records):
    """
    输入原标签组的记录字典，键为 (场景种子, 训练种子, 采样种子)。
    输出：每个场景下的记录键列表和训练种子的数量，供其他组按相同顺序取数。
    """
    scene_cases = {}
    train_seeds = set()
    tested_seeds = {}

    # 1. 同一场景下，可能有多个训练种子，也可能多次改变采样种子。
    for case in sorted(base_records):
        scene_seed, train_seed, sample_seed = case
        train_seeds.add(train_seed)

        if scene_seed not in scene_cases:
            scene_cases[scene_seed] = []
        scene_cases[scene_seed].append(case)

        # 2. 记录每个“场景 + 采样噪声”组合实际测试过哪些模型。
        pair = (scene_seed, sample_seed)
        if pair not in tested_seeds:
            tested_seeds[pair] = set()
        tested_seeds[pair].add(train_seed)

    # 如果整组有 3 个训练种子，那么每种场景和采样噪声组合都应测过这 3 个模型。
    for seeds in tested_seeds.values():
        if seeds != train_seeds:
            raise ValueError("不同训练种子的场景或采样种子不一致")

    return scene_cases, len(train_seeds)


def scene_means(records, scene_cases):
    """
    输入某种标签质量的记录字典和按场景分好的记录键。
    输出：形状为 (场景数, 4) 的数组，每行是同一场景多次评估的平均结果。
    """
    means = []
    for cases in scene_cases.values():
        # 取出同一场景的所有记录，每条记录包含成功标记、最高覆盖率、最终覆盖率和回落。
        scene_rows = []
        for case in cases:
            scene_rows.append(records[case])

        # 例如 3 次训练得到 (3, 4) 的数据。沿第 0 维求平均后保留 4 个指标。
        averages = np.mean(scene_rows, axis=0)
        means.append(averages)

    return np.array(means)


def summarize_repeats(episodes):
    """
    汇总不同训练种子在同一批场景上的表现。

    输入：episodes.csv 对应的逐场景字典列表。
    输出：effects.csv 的记录列表，每种模型设置和标签质量各占一行。
    """
    # 四列的顺序与 group_episodes 存入 records 的顺序一致。
    metric_names = ["success_rate", "max_coverage", "final_coverage", "coverage_drop"]
    experiments = group_episodes(episodes)
    results = []

    for setting, conditions in experiments.items():
        # 1. 固定模型和轮次，用原标签组确定场景和种子的排列顺序。
        policy, epoch, sampler, steps = setting
        clean_quality = (0, 0.0)
        if clean_quality not in conditions:
            raise ValueError("每种方法和轮次都需要原标签对照组")

        base_records = conditions[clean_quality]
        scene_cases, train_seed_count = group_scene_cases(base_records)
        clean_means = scene_means(base_records, scene_cases)

        # 2. 检查配对后，按相同顺序计算每个场景的平均结果。
        # 20 个场景各跑 3 个模型，得到 60 条记录，但统计区间仍按 20 个场景计算。
        for quality, records in conditions.items():
            shift, noise = quality
            if records.keys() != base_records.keys():
                raise ValueError("扰动组和原标签组未完全配对")

            test_means = scene_means(records, scene_cases)
            differences = test_means - clean_means
            low, high = resample_interval(differences)

            # 3. 一行结果中先记录实验条件，再逐列写入均值、相对原标签组的差值和区间。
            result = {
                "policy": policy,
                "epoch": epoch,
                "sampler": sampler,
                "inference_steps": steps,
                "shift_frames": shift,
                "noise_std_px": noise,
                "training_seeds": train_seed_count,
                "scenes": len(scene_cases),
                "episodes": len(records),
            }
            for column, name in enumerate(metric_names):
                values = test_means[:, column]
                changes = differences[:, column]
                result[name] = float(values.mean())
                result[name + "_delta"] = float(changes.mean())
                result[name + "_low"] = float(low[column])
                result[name + "_high"] = float(high[column])

            results.append(result)

    return results


def save_comparison(groups):
    """
    输入多组评估目录，每组内训练种子和轮次相同，首个目录为原标签组。
    输出：配对汇总表 comparison.csv 的路径，同时保存场景明细和跨种子汇总。
    """
    # 1. 把训练配置补到每条场景记录前面，方便合并不同模型的评估结果。
    setting_names = [
        "policy", "epoch", "sampler", "inference_steps",
        "training_seed", "shift_frames", "noise_std_px", "eval_dir",
    ]
    comparisons = []
    episodes = []
    for folders in groups:
        if not folders:
            continue

        clean_dir = folders[0]
        for folder in folders:
            result = paired_result(clean_dir, folder)
            comparisons.append(result)

            # 同一个模型的所有场景共用这些训练和评估设置。
            settings = {}
            for name in setting_names:
                settings[name] = result[name]

            # 每个场景复制一份配置，再补上 summary.csv 中的场景种子、采样种子和指标。
            _, _, rows = read_eval(folder)
            for row in rows:
                episode = settings.copy()
                episode.update(row)
                episodes.append(episode)

    # 2. 用逐场景记录汇总不同训练种子，保留各场景之间的配对关系。
    if not episodes:
        raise ValueError("没有可用于比较的场景")
    effects = summarize_repeats(episodes)

    # 3. 新建一个结果目录，分别保存三种粒度的表格。
    output = create_eval(OUTPUTS, "quality_study")
    tables = [
        ("comparison.csv", comparisons),
        ("episodes.csv", episodes),
        ("effects.csv", effects),
    ]
    for name, rows in tables:
        path = output / name
        column_names = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=column_names)
            writer.writeheader()
            writer.writerows(rows)

    return output / "comparison.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练并评估示范质量对照组")

    # 训练方法和存档设置。--runs 后面可以列出多个已有的训练目录名。
    parser.add_argument("--method", choices=["diffusion", "flow"], default="diffusion")
    parser.add_argument("--runs", nargs="+", help="复评已有训练目录，原标签组放第一项，跳过训练")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--compare-epoch", type=int, help="额外比较的中间轮次")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])

    # nargs="*" 允许传多个数值。只传 --noise 而不跟数值时，跳过抖动组。
    parser.add_argument("--shifts", type=int, nargs="*", default=[1])
    parser.add_argument("--noise", type=float, nargs="*", default=[8.0])

    # 闭环评估的场景和采样参数。
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--sample-start", type=int, help="首个采样种子，默认跟随场景编号")
    parser.add_argument("--inference-steps", type=int, default=10)
    args = parser.parse_args()

    comparison_path = run_study(
        method=args.method,
        epochs=args.epochs,
        seeds=args.seeds,
        shifts=args.shifts,
        noise=args.noise,
        episodes=args.episodes,
        start_seed=args.start_seed,
        inference_steps=args.inference_steps,
        sample_start=args.sample_start,
        runs=args.runs,
        compare_epoch=args.compare_epoch,
    )
    print("对比文件：", comparison_path)
