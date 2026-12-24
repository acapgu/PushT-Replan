"""
闭环评估分为两步。episode_metrics 先统计一条轨迹，aggregate_metrics 再汇总多个场景。
覆盖率用 0 到 1 表示，目标距离单位为像素，规划耗时单位为毫秒。
"""

import math

import numpy as np


# 达到 90% 就记录为接近目标。是否成功仍由环境返回的 success 决定。
NEAR_COVERAGE = 0.90


def mean_or_none(values):
    """输入一组数值，返回浮点平均值。没有样本时返回 None，避免与平均值为 0 混淆。"""
    if len(values) == 0:
        return None

    mean_value = np.mean(values)
    return float(mean_value)


def episode_metrics(trajectory, plan_steps, plan_ms):
    """
    从一条轨迹中统计覆盖率回落、接触情况、指令变化和规划耗时。

    输入：
        trajectory 保存逐步覆盖率、接触标志和实际执行的目标坐标。
        plan_steps 是每次重新规划时的动作下标，从 0 开始。
        plan_ms 是每次规划的耗时，与 plan_steps 一一对应。

    输出：单个场景的指标字典，供 evaluate_policy.py 补充到 summary.csv。
    """
    coverage = trajectory["coverages"]
    actions = trajectory["actions"]
    touch = trajectory["touch"]

    # 1. 找到覆盖率最高的一步，计算从最高点到最后一步回落了多少。
    # 数组下标从 0 开始，报告中把第一次执行动作记作第 1 步。
    peak_index = int(coverage.argmax())
    peak_step = peak_index + 1
    peak_coverage = coverage.max()
    final_coverage = coverage[-1]
    coverage_drop = float(peak_coverage - final_coverage)

    # 2. flatnonzero 返回所有满足条件的下标，取第一个就能知道首次接近的时间。
    # 如果一直没达到 90%，就没有对应的步号。
    near_mask = coverage >= NEAR_COVERAGE
    near_indices = np.flatnonzero(near_mask)
    first_near_step = None
    if len(near_indices) > 0:
        first_near_step = int(near_indices[0]) + 1

    # 3. touch 中每个 True 表示这一步推动器碰到了物块。
    contact_indices = np.flatnonzero(touch)
    contact_steps = len(contact_indices)
    contact_fraction = contact_steps / len(coverage)
    first_contact_step = None
    if contact_steps > 0:
        first_contact_step = int(contact_indices[0]) + 1

    # 4. 比较相邻两条指令的目标坐标。N 个目标会产生 N-1 个距离。
    # 先逐行相减得到 (dx, dy)，再沿每行的两个坐标计算直线距离。
    action_changes = np.diff(actions, axis=0)
    distances = np.linalg.norm(action_changes, axis=1)

    # 5. 把重新规划交界处的距离和同一段内部的距离分开统计。
    # 例如 plan_steps = [0, 8, 16]，第 8 号动作是新段的开头。
    # 它和第 7 号动作之间的距离保存在 distances[7]，因此要减 1。
    boundary_mask = np.zeros(len(distances), dtype=bool)
    for start_index in plan_steps[1:]:
        distance_index = int(start_index) - 1
        boundary_mask[distance_index] = True

    boundary_distances = distances[boundary_mask]
    within_distances = distances[~boundary_mask]

    return {
        "peak_step": peak_step,
        "coverage_drop": coverage_drop,
        "first_near_step": first_near_step,
        "first_contact_step": first_contact_step,
        "contact_fraction": contact_fraction,
        "action_delta": mean_or_none(distances),
        "boundary_delta": mean_or_none(boundary_distances),
        "within_delta": mean_or_none(within_distances),
        "plans": len(plan_ms),
        "plan_ms_mean": mean_or_none(plan_ms),
    }


def success_interval(wins, total):
    """
    根据成功次数 wins 和场景总数 total 估计成功率的波动范围。
    输出：Wilson 方法计算的 95% 置信区间，列表中依次为下限和上限。
    """
    # 1. 先计算观测到的成功率。1.96 对应双侧 95% 区间。
    p = wins / total
    z = 1.96
    z_squared = z ** 2

    # 2. Wilson 公式对小样本进行修正。即使 10 场全部失败，区间上限也可以大于 0。
    center = p + z_squared / (2 * total)
    variance = p * (1 - p)
    correction = z_squared / (4 * total)
    adjusted_variance = (variance + correction) / total
    margin = z * math.sqrt(adjusted_variance)
    scale = 1 + z_squared / total

    # 3. 将上下限限制在合法的概率范围内。
    low = (center - margin) / scale
    high = (center + margin) / scale
    return [max(0.0, low), min(1.0, high)]


def outcome_counts(rows):
    """
    输入每个场景的汇总字典列表，返回四类结果各自的场景数。
    每场只计入一类，四类数量相加应等于总场景数。
    """
    counts = {
        "successes": 0,    # 已成功
        "never_near": 0,   # 从未达到 90%
        "lost_near": 0,    # 曾达到 90%，最后又退回到 90% 以下
        "ended_near": 0,   # 最后仍达到 90%，但未成功
    }

    for row in rows:
        # 直接评估时读到布尔值和 None，从 CSV 读回时则是字符串和空字符串。
        if row["success"] in (True, "True"):
            counts["successes"] += 1
            continue

        if row["first_near_step"] in (None, ""):
            counts["never_near"] += 1
        elif float(row["final_coverage"]) < NEAR_COVERAGE:
            counts["lost_near"] += 1
        else:
            counts["ended_near"] += 1

    return counts


def aggregate_metrics(rows, plan_ms):
    """
    汇总一组闭环评估结果。

    输入：rows 中每个字典代表一个场景，plan_ms 包含所有场景的每次规划耗时。
    输出：整组指标字典，由 evaluate_policy.py 写入 metrics.json。
    """
    # 1. 统计全部场景的成功率。
    episode_count = len(rows)
    outcomes = outcome_counts(rows)
    wins = outcomes["successes"]
    success_rate = wins / episode_count
    interval = success_interval(wins, episode_count)

    # 2. 单独回答“曾经接近目标的场景中，最后有多少成功了？”
    # 布尔值求平均时，True 相当于 1，False 相当于 0。
    near_successes = []
    no_contact_count = 0
    for row in rows:
        if row["first_near_step"] is not None:
            near_successes.append(row["success"])
        if row["first_contact_step"] is None:
            no_contact_count += 1

    # 3. 延迟按每次重新规划统计。P50 是中位数，P95 表示第 95 百分位。
    plan_ms_p50 = np.percentile(plan_ms, 50)
    plan_ms_p95 = np.percentile(plan_ms, 95)

    result = {"episodes": episode_count}
    result.update(outcomes)
    result["success_rate"] = success_rate
    result["success_ci95"] = interval
    result["near_count"] = len(near_successes)
    result["near_success_rate"] = mean_or_none(near_successes)
    result["no_contact_count"] = no_contact_count
    result["plans"] = len(plan_ms)
    result["plan_ms_mean"] = mean_or_none(plan_ms)
    result["plan_ms_p50"] = float(plan_ms_p50)
    result["plan_ms_p95"] = float(plan_ms_p95)

    # 4. 其余指标按场景求平均。没有接触的场景不参与首次接触步数的平均。
    metric_names = [
        "max_coverage", "final_coverage", "coverage_drop", "steps",
        "first_contact_step", "contact_fraction",
        "action_delta", "boundary_delta", "within_delta",
    ]
    for name in metric_names:
        values = []
        for row in rows:
            value = row[name]
            if value is not None:
                values.append(value)

        result["mean_" + name] = mean_or_none(values)

    return result
