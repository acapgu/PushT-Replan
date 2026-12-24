"""
第一阶段：读取已保存的闭环轨迹，统计接近目标后何时容易失手。

在项目根目录运行 python -m pusht.analysis.diagnose_degradation。
只使用 NumPy 和已有评估文件，不加载模型，也不启动仿真。
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from pusht.experiments import OUTPUTS, PROJECT_DIR, create_eval


# 各阈值是探索性分组，暂时不用于控制机器人。
MIN_COVERAGE = 0.80
DROP_LIMIT = 0.05
HORIZON = 8


def coverage_band(before):
    """输入执行前的覆盖率，返回它所在的区间。每个区间包含左端点。"""
    if before < 0.85:
        return "80%-85%"
    if before < 0.88:
        return "85%-88%"
    if before < 0.90:
        return "88%-90%"
    return "90%及以上"


def contact_history(touch, i):
    """
    输入逐步接触标记和将要执行的动作下标，返回最近两步的接触变化。
    touch[i] 在执行动作 i 后才知道，所以这里只使用 i-2 和 i-1。
    """
    if i < 2:
        return "历史不足"
    if touch[i - 2]:
        if touch[i - 1]:
            return "连续接触"
        return "刚脱离"
    if touch[i - 1]:
        return "刚接触"
    return "连续未接触"


def episode_rows(data, success):
    """
    输入一条轨迹和整局成功标志，逐步返回目标附近的动作记录。
    当前动作执行前的信息用于分组，之后的覆盖率只用于判断结果。
    """
    states = data["states"]
    actions = data["actions"]
    coverage = data["coverages"]
    touch = data["touch"]
    plan_steps = data["plan_steps"]
    n = len(actions)
    if len(states) != n + 1 or len(coverage) != n or len(touch) != n:
        raise ValueError("状态、动作、覆盖率或接触记录的长度不匹配")
    if len(plan_steps) == 0 or plan_steps[0] != 0:
        raise ValueError("缺少初始规划记录")

    # 1. 动作从下标 0 开始，段内步号从 1 开始。即使覆盖率低也要更新段起点。
    # 第一个动作之前的覆盖率没有保存，所以从第二个动作开始统计。
    starts = set(plan_steps)
    start = 0
    for i in range(1, n):
        if i in starts:
            start = i
        position = i - start + 1
        before = float(coverage[i - 1])
        if before < MIN_COVERAGE:
            continue

        # 2. 指令的跳变和物块实际移动是两个量。物块运动使用上一步的状态差。
        command_change = actions[i] - actions[i - 1]
        jump = np.linalg.norm(command_change)
        block_change = states[i, 2:4] - states[i - 1, 2:4]
        block_motion = np.linalg.norm(block_change)
        angle_change = states[i, 4] - states[i - 1, 4]
        # 角度会跨过 0 和 2π，取绝对值较小的那段转角。
        angle_change = (angle_change + np.pi) % (2 * np.pi) - np.pi

        # 3. 例如从 91% 降到 85%，下降 6 个百分点，记为一次明显回落。
        after = float(coverage[i])
        drop = before - after

        # 4. 再看从当前动作起第 8 步的结果。两组都用固定窗口，允许跨过重规划。
        # 成功提前结束时沿用成功覆盖率。超时且不足 8 步时留空，避免误判成恢复。
        end = i + HORIZON - 1
        below_at_8 = None
        if end < n or success:
            end = min(end, n - 1)
            later = float(coverage[end])
            below_at_8 = before - later >= DROP_LIMIT

        phase = "第3步起"
        if position <= 2:
            phase = "第1-2步"
        jump_group = "低于20像素"
        if jump >= 20:
            jump_group = "至少20像素"

        yield {
            "step": i + 1,
            "position": position,
            "phase": phase,
            "band": coverage_band(before),
            "contact": contact_history(touch, i),
            "jump_px": float(jump),
            "jump_group": jump_group,
            "block_motion_px": float(block_motion),
            "block_turn_rad": abs(float(angle_change)),
            "before": before,
            "after": after,
            "drop": drop,
            "degraded": drop >= DROP_LIMIT,
            "below_at_8": below_at_8,
        }


def collect_rows(study):
    """按实验对照表逐场读取原始轨迹，返回动作记录列表和读取的轨迹总数。"""
    with (study / "comparison.csv").open(encoding="utf-8-sig", newline="") as file:
        runs = list(csv.DictReader(file))

    rows = []
    seen = set()
    for run in runs:
        folder = PROJECT_DIR / run["eval_dir"]
        with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
            episodes = list(csv.DictReader(file))
        if len(episodes) != int(run["episodes"]):
            raise ValueError(f"{folder} 的场景数量与对照表不一致")

        for episode in episodes:
            seed = int(episode["seed"])
            path = folder / f"trajectory_seed_{seed}.npz"
            if path in seen:
                raise ValueError(f"同一轨迹被重复引用：{path}")
            seen.add(path)
            success = episode["success"] == "True"
            with np.load(path) as data:
                for row in episode_rows(data, success):
                    row["seed"] = seed
                    row["sample_seed"] = episode["sample_seed"]
                    row["training_seed"] = run["training_seed"]
                    row["epoch"] = run["epoch"]
                    row["shift"] = run["shift_frames"]
                    row["noise"] = run["noise_std_px"]
                    row["eval_dir"] = run["eval_dir"]
                    rows.append(row)
    return rows, len(seen)


def summarize(rows, fields):
    """
    按指定字段分组。每组的分母是符合条件的全部动作，包含成功场景中的动作。
    输出每组的机会次数、单步回落次数和第 8 步仍明显低于起点的次数。
    """
    groups = {}
    for row in rows:
        values = []
        for field in fields:
            values.append(row[field])
        key = tuple(values)
        if key not in groups:
            groups[key] = []
        groups[key].append(row)

    results = []
    for key in sorted(groups):
        records = groups[key]
        drops = 0
        valid = 0
        still_below = 0
        scenes = set()
        for row in records:
            scenes.add(row["seed"])
            if row["degraded"]:
                drops += 1
                # 只在已经发生单步回落且有足够后续记录的动作中检查恢复情况。
                if row["below_at_8"] is not None:
                    valid += 1
                    if row["below_at_8"]:
                        still_below += 1

        result = dict(zip(fields, key))
        result["scenes"] = len(scenes)
        result["actions"] = len(records)
        result["drops"] = drops
        result["drop_rate"] = drops / len(records)
        result["valid_drops_at_8"] = valid
        result["still_below_at_8"] = still_below
        results.append(result)
    return results


def save_table(path, rows):
    """把字典列表保存为带表头的 CSV，便于用 Excel 打开。"""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(study):
    """读取实验目录，保存逐步记录、分层统计和可直接粘贴的简报，返回新目录。"""
    rows, total = collect_rows(study)
    if not rows:
        raise ValueError("没有达到目标附近的动作记录")

    # 简报固定看末轮的原标签组，避免把不同训练时长、不同标签的结果混在一起。
    last_epoch = max(int(row["epoch"]) for row in rows)
    primary = []
    for row in rows:
        if int(row["epoch"]) != last_epoch:
            continue
        if int(row["shift"]) == 0 and float(row["noise"]) == 0:
            primary.append(row)
    if not primary:
        raise ValueError("找不到末轮原标签组")

    output = create_eval(study, "degradation")
    save_table(output / "steps.csv", rows)
    # 在相同覆盖率区间、接触历史和训练条件下，再比较段首与段内的退化率。
    fields = ["epoch", "shift", "noise", "training_seed", "band", "contact", "phase"]
    strata = summarize(rows, fields)
    save_table(output / "strata.csv", strata)

    lines = [
        f"共读取 {total} 条轨迹。下表仅看第 {last_epoch} 轮原标签组，执行前覆盖率至少 80%。",
        "分组 | 单步回落/动作数 | 回落率 | 第8步仍低/可观察回落数 | 场景数",
    ]
    for field in ("phase", "position", "contact", "band", "jump_group"):
        for result in summarize(primary, [field]):
            label = result[field]
            if field == "position":
                label = f"段内第{label}步"
            lines.append(
                f"{label} | {result['drops']}/{result['actions']} | {result['drop_rate']:.2%} | "
                f"{result['still_below_at_8']}/{result['valid_drops_at_8']} | {result['scenes']}"
            )
    brief = "\n".join(lines)
    (output / "brief.txt").write_text(brief, encoding="utf-8")
    print(brief)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第一阶段，定位目标附近的覆盖率回落")
    parser.add_argument("--study", type=Path, default=OUTPUTS / "quality_study")
    args = parser.parse_args()
    output_dir = main(args.study)
    print("结果目录：", output_dir)
