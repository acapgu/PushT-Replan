import numpy as np
import gymnasium as gym
import gym_pusht    # 虽然没有直接出现在函数调用中，但它负责注册环境，使 gym.make() 能找到 "gym_pusht/PushT-v0"。
from pusht.data.dataset import keypoint_obs

# 从训练集反推出的9个物块局部关键点
# 排列顺序与原始数据集一致
BLOCK_KEYPOINTS = np.array([
    [  9.269786,  90.040974],
    [-60.983472,  -1.186730],
    [ 60.912756,  -1.393363],
    [ -0.270504,  25.543625],
    [-14.064928, 122.815854],
    [ 39.002738,  32.857404],
    [-39.966414,  32.729655],
    [-16.824344,  62.863179],
    [ 23.541461,  -1.700288],
])

def make_env(max_steps=300):
    """按最大执行步数 max_steps 创建并返回 Push-T 环境，支持读取状态和渲染彩色图像。"""
    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="state",   # 使用状态接口
        render_mode="rgb_array",    # 使用渲染模式为 RGB 图像数组
        max_episode_steps=max_steps,
        visualization_width=256,
        visualization_height=256,
    )

def state_from_info(info):
    """
    将模拟器返回的位置和朝向整理为训练时使用的单帧状态。

    输入：环境信息字典 info，其中 pos_agent 是推动器位置，block_pose 是物块位姿。
    输出：float32 数组 (5,)，依次为推动器 x、y，物块 x、y 和朝向角，角度范围为 [0, 2π)。
    """
    # concatenate 将两个数组沿指定轴连接起来，这里是将 agent 的位置和 block 的位姿拼接成一个 5 维状态向量
    state = np.concatenate([
        info["pos_agent"],
        info["block_pose"],
    ])
    # 保持朝向不变，将角度统一表示在一圈之内
    state[4] = state[4] % (2 * np.pi)
    return np.asarray(state, dtype=np.float32)

def keypoint_obs_from_state(state):
    """
    按物块位姿重建 9 个关键点，保持与训练回放相同的排列顺序。

    输入：单帧原始状态数组 state (5,)，包含推动器位置和物块位姿。
    输出：未归一化的 float32 数组 (20,)，前 18 项为关键点世界坐标，末两项为推动器坐标。
    """
    state = np.asarray(state, dtype=np.float64)
    # 1. 提取物块位置与角度
    block_x, block_y, angle = state[2:5]
    # 2. 提取9个关键点局部坐标
    local_x = BLOCK_KEYPOINTS[:, 0]
    local_y = BLOCK_KEYPOINTS[:, 1]
    # 3. 计算旋转角度的正弦和余弦
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    # 4. 计算世界坐标
    world_x = block_x + local_x * cos_a - local_y * sin_a
    world_y = block_y + local_x * sin_a + local_y * cos_a
    # 5. 将横纵坐标组合为 (9, 2)
    points = np.column_stack([world_x, world_y])
    # 6. 增加帧数维度，适配已有的关键点处理函数
    states = state.reshape(1, 5)
    keypoints = points.reshape(1, 9, 2)
    # 7. 复用已有函数
    obs = keypoint_obs(states, keypoints)
    return obs[0]


def track_block_contact(env):
    """
    给刚 reset 的 Push-T 环境挂接碰撞记录，过滤掉碰墙等无关接触。

    返回布尔列表。调用者每次 env.step 前追加 False，物理子步发生接触时改为 True。
    """
    sim = env.unwrapped
    touch = []

    def record_contact(arbiter, space, data):
        """按碰撞双方更新本步接触标志，同时保留模拟器原来的碰撞统计。"""
        bodies = {shape.body for shape in arbiter.shapes}
        if sim.agent in bodies and sim.block in bodies:
            touch[-1] = True
        sim._handle_collision(arbiter, space, data)

    # gym-pusht 0.1.8 使用这个拼写，每次 reset 都会重建碰撞处理器。
    sim.collision_handeler.post_solve = record_contact
    return touch


def run_episode(
    env,
    action_fn,
    seed,
    record_frames=False,
    after_step=None,
):
    """
    重置环境并逐步执行策略，直到任务结束或超时。

    输入：
        env 为 Push-T 环境，seed 决定初始场景，record_frames 控制是否记录图像。
        action_fn 接收状态数组 (5,)，返回目标坐标 (2,)。
        after_step 可选，在动作执行完后接收本步覆盖率和接触标志，供下一步判断风险。

    输出：
        summary 字典记录步数、成功标记、最高和最终覆盖率等指标。
        trajectory 字典含 N+1 个状态和 N 步的原始动作、实际动作、覆盖率及物块接触标志。
        frames 为渲染图像列表，关闭录像时为空。
    """
    # 1. 重置环境，获取初始状态和信息，开始一条新轨迹
    observation, info = env.reset(seed=seed)
    state = state_from_info(info)
    touch = track_block_contact(env)
    assert observation.shape == (5,)
    assert env.action_space.shape == (2,)
    # 2. 初始化轨迹数据结构
    states = [state.copy()]
    raw_actions = []    # 记录模型预测的动作
    actions = []    # 记录实际执行的动作（可能被裁剪）
    coverages = []  # 记录每步的覆盖率
    frames = [] # 记录每步的图像帧（如果需要）
    clipped_steps = 0 # 记录动作被裁剪的步数
    step_count = 0

    if record_frames:# 如果需要记录图像帧，则在轨迹开始时渲染一帧
        frames.append(env.render())
    while True:
        # 根据当前状态预测动作
        raw_action = np.asarray(
            action_fn(state),
            dtype=np.float32,
        )
        if raw_action.shape != (2,):
            raise ValueError(
                f"动作形状应为 (2,)，实际为 {raw_action.shape}"
            )
        if not np.isfinite(raw_action).all():
            raise ValueError("动作包含 NaN 或无穷大")
        # 将目标位置限制在环境允许的范围
        action = np.clip(
            raw_action,
            env.action_space.low,
            env.action_space.high,
        ).astype(np.float32)
        # 如果动作被裁剪，增加裁剪计数器
        if np.any(action != raw_action):
            clipped_steps += 1
        # 每个控制步只记一次接触，包含这个控制步内的所有物理子步。
        touch.append(False)
        observation, reward, terminated, truncated, info = env.step(
            action
        )
        # 从新信息中取出新状态
        state = state_from_info(info)
        step_count += 1
        # 记录轨迹数据
        raw_actions.append(raw_action.copy())
        actions.append(action.copy())
        states.append(state.copy())
        coverages.append(float(info["coverage"]))
        if after_step is not None:
            after_step(coverages[-1], touch[-1])
        if record_frames:
            frames.append(env.render())
        # 如果环境结束，就退出循环
        if terminated or truncated:
            break
    # 6. 汇总轨迹信息
    summary = {
        "seed": seed,
        "steps": step_count,
        "success": bool(info["is_success"]),
        "max_coverage": max(coverages),
        "final_coverage": coverages[-1],
        "clipped_fraction": clipped_steps / step_count,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
    # 7. 将轨迹数据转换为 NumPy 数组
    trajectory = {
        "states": np.asarray(states, dtype=np.float32),
        "raw_actions": np.asarray(raw_actions, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "coverages": np.asarray(coverages, dtype=np.float32),
        "touch": np.asarray(touch, dtype=bool),
    }

    return summary, trajectory, frames

# if __name__ == "__main__":
#     env = make_env()
#     try:
#         observation, info = env.reset(seed=1000)
#         state = state_from_info(info)
#         obs = keypoint_obs_from_state(state)
#         print("原始状态：", state)
#         print("关键点观察：", obs)
#     finally:
#         env.close()
