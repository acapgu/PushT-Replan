"""闭环实验的动作选择规则。每局新建一个控制器，历史信息不跨场景。"""

from time import perf_counter

import numpy as np

from pusht.analysis.diagnose_degradation import MIN_COVERAGE
from pusht.analysis.intervention_window import new_plan
from pusht.evaluation.geometry_finish import GeometryFinish


# 离线标定后固定阈值，评估时不使用当前场景的未来信息。
# 位移阈值取高覆盖接触阶段推动器单步位移的第 75 百分位，单位为像素。
SPEED_LIMIT = 4.518457651138306
PREVIOUS_DROP_LIMIT = 0.01

# 随机对照组使用离线标定的条件触发概率，和风险组共享可触发阶段。
RANDOM_PROBABILITY = 0.1988555078683834

METHODS = {
    "A": "原计划",
    "B": "风险时缩短一步",
    "C": "风险时重规划",
    "D": "风险时四选一",
    "E": "每步四选一",
    "F": "接触阶段随机重规划",
    "G": "流匹配加几何精调",
}


def eligible_step(coverage, touched, previous_drop):
    """输入上一步覆盖率、接触标志及回落量，返回 C 和 F 是否都具备判断条件。"""
    # 前两步还没有两次覆盖率，原有 C 组此时不会触发，F 也不参与抽签。
    if previous_drop is None:
        return False
    return coverage >= MIN_COVERAGE and touched


def at_risk(coverage, touched, previous_drop, movement):
    """
    输入最近一次覆盖率、接触标志、上一步回落量和推动器实际位移（像素）。
    返回布尔值。沿用离线筛选条件，仅尝试预防首次明显回落。
    """
    if not eligible_step(coverage, touched, previous_drop):
        return False
    if previous_drop >= PREVIOUS_DROP_LIMIT:
        return False
    return movement > SPEED_LIMIT


class RiskController:
    """先让原策略更新一次观察，再根据已经发生的运动决定是否替换计划。"""

    def __init__(self, policy, method, sample_seed, action_space, training_seed=0):
        """输入策略、组名、采样种子、动作范围和训练种子，重置本局队列与记录。"""
        if method not in METHODS:
            raise ValueError(f"未知实验组 {method}")
        self.policy = policy
        self.policy.reset(seed=sample_seed)
        self.method = method
        self.sample_seed = sample_seed
        self.low = action_space.low
        self.high = action_space.high
        # 抽签使用独立的 NumPy 生成器，不能消耗策略生成动作时使用的随机数。
        # 每个训练种子与场景都有固定的抽签序列，改变运行顺序不会改变结果。
        if method == "F":
            self.trigger_rng = np.random.default_rng([training_seed, sample_seed])
        if method == "G":
            self.finish = GeometryFinish()

        self.previous_position = None
        self.coverage = None
        self.previous_drop = None
        self.touched = False
        self.eligible = []
        self.risks = []
        self.triggered = []
        self.choices = []
        self.decision_ms = []

    def observe(self, coverage, touched):
        """动作执行完毕后接收覆盖率和接触标志，更新下次决策需要的历史，无返回值。"""
        if self.coverage is not None:
            self.previous_drop = self.coverage - coverage
        self.coverage = coverage
        self.touched = touched

    def choose_plan(self, position, original):
        """
        输入当前推动器坐标和原计划首个目标，均为 (2,) 数组。
        返回选择的目标坐标和候选编号。0 表示保留原队列，1–3 表示接管整段新计划。
        """
        best_target = original
        best_policy = self.policy
        best_number = 0
        best_distance = np.linalg.norm(original - position)

        # C 和 F 直接执行第一个新计划。D、E 用同样的第一条，再额外比较两条。
        # 每个候选从同一观察历史出发，独立采样，不消耗主策略的随机数。
        step_index = len(self.choices)
        seed_base = self.sample_seed * 1000000 + step_index * 1000
        for number in range(1, 4):
            branch, target = new_plan(self.policy, seed_base + number)
            target = np.clip(target, self.low, self.high)
            if self.method in ("C", "F"):
                self.policy = branch
                return target, number

            distance = np.linalg.norm(target - position)
            if distance < best_distance:
                best_distance = distance
                best_target = target
                best_policy = branch
                best_number = number

        # 新计划的第一个目标已取出，下一步应继续执行它剩下的队列。
        self.policy = best_policy
        return best_target, best_number

    def should_trigger(self, eligible, risk):
        """输入当前阶段和风险判断两个布尔值，返回本步是否启动干预。"""
        if self.method == "A":
            return False
        if self.method == "E":
            return True
        if self.method == "F":
            if not eligible:
                return False
            # 不用推动器位移或回落量的大小决定是否重规划。
            draw = self.trigger_rng.random()
            return draw < RANDOM_PROBABILITY
        return risk

    def __call__(self, state):
        """输入执行前的原始状态 (5,)，返回本步目标 (2,)，同步记录触发和实际选择。"""
        start = perf_counter()
        position = state[:2]
        risk = False
        eligible = eligible_step(self.coverage, self.touched, self.previous_drop)
        # F 也记录 C 在当前状态的判断，用于事后分析，不参与抽签。
        if eligible:
            movement = np.linalg.norm(position - self.previous_position)
            risk = at_risk(self.coverage, self.touched, self.previous_drop, float(movement))
        self.previous_position = position.copy()

        # G 采用一次性阶段切换。触发标记只记接管时刻，-2 表示此步由几何控制器执行。
        if self.method == "G":
            was_active = self.finish.active
            target = self.finish.action(state, self.coverage, self.policy)
            switched = self.finish.active and not was_active
            self.eligible.append(eligible)
            self.risks.append(risk)
            self.triggered.append(switched)
            self.choices.append(-2 if self.finish.active else 0)
            self.decision_ms.append((perf_counter() - start) * 1000)
            return target

        raw = self.policy(state)
        original = np.clip(raw, self.low, self.high)
        # 未干预时交回原始输出，沿用 run_episode 的裁剪和越界统计。
        target = raw
        choice = 0
        trigger = self.should_trigger(eligible, risk)
        if trigger:
            if self.method == "B":
                # 只缩短当前一步，不丢弃剩余动作。用 -1 与换计划区分。
                target = position + 0.5 * (original - position)
                choice = -1
            else:
                target, choice = self.choose_plan(position, original)
                if choice == 0:
                    target = raw

        # 采样已经将结果从 GPU 取回 NumPy。这里包含队列取动作和候选比较，不含仿真。
        elapsed_ms = (perf_counter() - start) * 1000
        self.eligible.append(eligible)
        self.risks.append(risk)
        self.triggered.append(trigger)
        self.choices.append(choice)
        self.decision_ms.append(elapsed_ms)
        return target
