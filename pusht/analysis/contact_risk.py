"""
接触后的退化分析。项目根目录运行 python -m pusht.analysis.contact_risk。
沿用第一阶段的覆盖率和回落定义，只读取已有评估数据。
"""

import argparse
from pathlib import Path

import numpy as np

from pusht.analysis.diagnose_degradation import collect_rows, save_table, summarize
from pusht.experiments import OUTPUTS, PROJECT_DIR, create_eval


# 当前 Gym-PushT 环境的固定目标位姿中，物块参考点的目标坐标是 (256, 256)。
GOAL_XY = np.array([256.0, 256.0])


def add_motion(row, states, actions, coverage):
    """
    输入单步记录和对应轨迹的状态、指令、覆盖率数组。
    在记录中补充执行前可见的运动量、指令方向和上一步回落。无返回值。
    """
    # 报告中的第 3 步对应动作下标 2，执行之前已经有 states[2]。
    i = row["step"] - 1
    pusher = states[i, :2]
    previous_pusher = states[i - 1, :2]
    displacement = pusher - previous_pusher
    row["pusher_px"] = float(np.linalg.norm(displacement))
    row["turn_deg"] = float(np.degrees(row["block_turn_rad"]))

    # 与上一条指令的跳变不同，这里比较当前目标和推动器实际位置。
    command = actions[i] - pusher
    row["reach_px"] = float(np.linalg.norm(command))

    # 点积为负，表示指令与物块到目标的平移方向夹角大于 90 度。
    # 这是几何上的方向关系。物块有时需要旋转，反向指令也可能有用。
    block = states[i, 2:4]
    to_goal = GOAL_XY - block
    projection = np.dot(command, to_goal)
    if row["reach_px"] < 1e-6 or np.linalg.norm(to_goal) < 1e-6:
        row["direction"] = "方向未定义"
    elif projection < 0:
        row["direction"] = "反向"
    else:
        row["direction"] = "同向或垂直"

    # 本脚本只选最近两步接触历史已知的动作，此时 i 至少为 2。
    # coverage[i] 是执行后的结果，不能拿它决定是否提前预警。
    previous_drop = float(coverage[i - 2]) - row["before"]
    row["previous_drop"] = previous_drop
    if previous_drop >= 0.01:
        row["trend"] = "已回落至少1个百分点"
    else:
        row["trend"] = "上一步未明显回落"


def contact_rows(study):
    """
    输入实验目录。筛选第 18 轮原标签流匹配模型，上一步接触过物块的动作。
    返回动作记录列表。保留成功和失败轨迹，不根据未来结果筛选。
    """
    rows, total = collect_rows(study)
    trajectories = {}
    for row in rows:
        if int(row["epoch"]) != 18 or int(row["shift"]) != 0:
            continue
        if float(row["noise"]) != 0 or "flow_unet" not in row["eval_dir"]:
            continue
        if row["contact"] not in ("刚接触", "连续接触"):
            continue

        # 同一场景有不同训练种子的模型，用评估目录和场景号共同定位轨迹。
        folder = PROJECT_DIR / row["eval_dir"]
        path = folder / f"trajectory_seed_{row['seed']}.npz"
        if path not in trajectories:
            trajectories[path] = []
        trajectories[path].append(row)

    selected = []
    for path, records in trajectories.items():
        with np.load(path) as data:
            states = data["states"]
            actions = data["actions"]
            coverage = data["coverages"]
            for row in records:
                add_motion(row, states, actions, coverage)
                selected.append(row)

    if not selected:
        raise ValueError("该目录没有第 18 轮原标签流匹配接触记录，请检查 --study")
    print(f"读取 {total} 条轨迹，筛选出 {len(selected)} 个接触后的动作。")
    return selected


def split_motion(rows, field):
    """
    输入接触动作记录和运动指标名，按第 75 百分位分组，返回分界值。
    两类接触和所有训练种子共用分界值，后续子集不重新选择阈值。
    """
    values = []
    for row in rows:
        values.append(row[field])
    threshold = float(np.percentile(values, 75))

    group_name = field + "_group"
    for row in rows:
        if row[field] > threshold:
            row[group_name] = "高"
        else:
            row[group_name] = "其余"
    return threshold


def main(study):
    """输入实验目录，保存简报、逐步记录和分层统计，返回新的结果目录。"""
    rows = contact_rows(study)
    early = []
    for row in rows:
        if row["previous_drop"] < 0.01:
            early.append(row)

    # 相同控制频率下，每步位移和转角可用来比较运动快慢。
    factors = {
        "contact": "接触历史",
        "direction": "指令方向",
        "trend": "上一步趋势",
    }
    motion_fields = {
        "pusher_px": "推动器位移(px)",
        "block_motion_px": "物块位移(px)",
        "turn_deg": "物块转角(度)",
        "reach_px": "目标距推动器(px)",
    }
    for field, name in motion_fields.items():
        threshold = split_motion(rows, field)
        factors[field + "_group"] = f"{name} 高>{threshold:.2f}"

    lines = ["分组 | 全部接触后的回落/动作 | 上一步未明显回落时的回落/动作"]
    strata = []
    for field, name in factors.items():
        # 第二列以全部接触动作作分母，第三列排除已经明显回落的动作。
        early_rates = {}
        for result in summarize(early, [field]):
            group = result[field]
            early_rates[group] = (
                f"{result['drops']}/{result['actions']} ({result['drop_rate']:.1%})"
            )
        for result in summarize(rows, [field]):
            group = result[field]
            rate = f"{result['drops']}/{result['actions']} ({result['drop_rate']:.1%})"
            early_rate = early_rates.get(group, "无样本")
            lines.append(f"{name} {group} | {rate} | {early_rate}")

        # 明细按相同覆盖率、接触历史及训练种子分开，便于检查汇总趋势是否一致。
        if field != "contact":
            for result in summarize(rows, ["training_seed", "band", "contact", field]):
                result["factor"] = field
                result["group"] = result.pop(field)
                strata.append(result)

    output = create_eval(study, "contact_risk")
    save_table(output / "steps.csv", rows)
    save_table(output / "strata.csv", strata)
    brief = "\n".join(lines)
    brief_path = output / "brief.txt"
    brief_path.write_text(brief, encoding="utf-8")
    print(brief)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分析接触后的动作风险")
    parser.add_argument("--study", type=Path, default=OUTPUTS / "quality_study")
    args = parser.parse_args()
    output_dir = main(args.study)
    print("结果目录：", output_dir)
