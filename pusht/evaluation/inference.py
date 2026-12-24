import numpy as np
import torch
from collections import deque
from pusht.models.model import BCPolicy, NoisePredictor
from pusht.models.diffusion import sample_actions
from pusht.models.flow_matching import sample_flow_actions
from pusht.data.dataset import normalize, denormalize
from pusht.models.unet import CondUnet1d

def load_policy(checkpoint_path, device, weights="auto"):
    """
    读取训练存档，在指定设备上恢复策略及其数据处理参数。

    输入：模型路径、设备和权重类型。auto 使用训练时选优的权重，旧模型默认为 raw。

    输出：
        model 为已切换到评估模式的模型。
        stats 字典包含观察和动作的归一化数组、观察维度及观察步数。
        checkpoint 为原始存档字典，含模型配置、权重和训练记录等信息。
    """
    checkpoint = torch.load(
        checkpoint_path,
        # 指定加载到的设备，确保模型和数据在同一设备上
        map_location=device,
        # 只加载模型的权重，而不加载优化器状态等其他信息
        weights_only=True,
    )
    model_config = checkpoint["model_config"]
    policy_type = checkpoint.get("policy_type", "bc_mlp")
    obs_dim = model_config["obs_dim"]
    # 1. 根据策略类型检查每帧观察的维度
    is_unet = policy_type in ("diffusion_unet", "flow_unet")
    expected_dim = 20 if is_unet else 5

    if obs_dim != expected_dim:
        raise ValueError(
            f"{policy_type} 需要 {expected_dim} 维观察，"
            f"实际为 {obs_dim} 维"
            )
    # 2. 根据训练时保存的配置创建网络
    if is_unet:
        model = CondUnet1d(**model_config)
    elif policy_type == "diffusion_mlp":
        model = NoisePredictor(**model_config)
    elif policy_type == "bc_mlp":
        model = BCPolicy(**model_config)
    else:
        raise ValueError(f"未知模型类型：{policy_type}")
    # 3. 加载训练好的模型参数，切换到评估模式
    model = model.to(device)
    if weights == "auto":
        weights = checkpoint.get("selection_weights", "raw")
    if weights not in ("raw", "ema"):
        raise ValueError("权重类型必须是 auto、raw 或 ema")
    key = "ema_state_dict" if weights == "ema" else "model_state_dict"
    if checkpoint.get(key) is None:
        raise ValueError(f"该模型没有 {weights} 权重，请检查训练配置")
    model.load_state_dict(checkpoint[key])
    model.eval()
    # 4. 统一不同模型的归一化统计量名称
    metadata = checkpoint["metadata"]
    names = ["x_center", "x_scale", "y_center", "y_scale"]
    if is_unet:
        saved_names = names
    else:
        saved_names = ["x_mean", "x_std", "y_mean", "y_std"]

    # 5. 将统计量转换为 NumPy 数组
    stats = {}
    for name, saved_name in zip(names, saved_names):
        stats[name] = (
            metadata[saved_name]
            .detach()
            .cpu()
            .numpy()
        )
    # 6. 保存推理时需要的观察维度和观察帧数
    stats["obs_dim"] = obs_dim
    stats["weights"] = weights
    stats["policy_type"] = policy_type
    stats["obs_horizon"] = model_config.get("obs_horizon", 1)

    return model, stats, checkpoint


def predict_action(model, stats, state, device):
    """
    用行为克隆策略从单帧状态预测一个动作。

    输入：模型、统计量字典 stats、原始状态数组 state (5,) 和设备 device。
    输出：float32 数组 (2,)，表示环境坐标系下推动器的目标位置 (x, y)。
    """
    # np.asarray()的作用是将输入转换为numpy数组
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (5,):
        raise ValueError(
            f"期望单个状态形状为 (5,)，实际为 {state.shape}"
        )
    # 1. 使用训练时保存的统计量归一化
    normalized_state = normalize(
        state,
        stats["x_center"],
        stats["x_scale"],
    )
    # 2. 转成张量，并增加批量维
    # unsqueeze(0) 的作用是给张量增加一个维度，这里是为了将单个样本的状态转换为批量形式。
    observation = torch.as_tensor(
        normalized_state,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    # 3. 模型输出归一化动作
    with torch.no_grad():
        normalized_action = model(observation)
    # 4. 去掉批量维，转换回 NumPy
    normalized_action = (
        normalized_action
        .squeeze(0)
        .cpu()
        .numpy()
    )
    # 5. 恢复为模拟器使用的目标位置
    action = denormalize(
        normalized_action,
        stats["y_center"],
        stats["y_scale"],
    )
    if not np.isfinite(action).all():
        raise ValueError("预测动作包含 NaN 或无穷大")

    return np.asarray(action, dtype=np.float32)


def predict_diffusion_actions(
    model,
    stats,
    scheduler,
    raw_obsseq,
    device,
    generator=None,
    inference_steps=None,
):
    """
    根据一段观察生成完整动作序列，并还原到环境坐标。

    输入：
        模型、统计量、调度器、设备、可选随机数生成器和采样步数。流匹配无需调度器。
        raw_obsseq 为未归一化的观察数组 (观察步数, 观察维度)，不含批次维。

    输出：float32 数组 (预测步数, 2)，每行是一个目标坐标，由控制器选出要执行的部分。
    """
    raw_obsseq = np.asarray(raw_obsseq, dtype=np.float32)
    expected_shape = (stats["obs_horizon"], stats["obs_dim"])
    if raw_obsseq.shape != expected_shape:
        raise ValueError(
            f"观察序列应为 {expected_shape}，"
            f"实际为 {raw_obsseq.shape}"
        )
    # 1. 使用训练时保存的统计量归一化
    norm_obsseq = normalize(
        raw_obsseq,
        stats["x_center"],
        stats["x_scale"],
    )
    # 2. 增加批量维，得到 (1, 观察帧数, obs_dim)
    obsseq = torch.as_tensor(
        norm_obsseq,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    # 3. 从随机噪声生成归一化动作
    # 仅动作生成过程不同，观察预处理和动作坐标还原完全一致。
    if stats.get("policy_type") == "flow_unet":
        norm_actseq = sample_flow_actions(
            model, obsseq, 10 if inference_steps is None else inference_steps, generator
        )
    else:
        norm_actseq = sample_actions(
            model, scheduler, obsseq,
            generator=generator, inference_steps=inference_steps,
        )
    # 4. 去掉批量维，恢复实际目标坐标
    norm_actseq = norm_actseq.squeeze(0).cpu().numpy()
    actseq = denormalize(
        norm_actseq,
        stats["y_center"],
        stats["y_scale"],
    )
    if not np.isfinite(actseq).all():
        raise ValueError("生成动作包含 NaN 或无穷大")

    return np.asarray(actseq, dtype=np.float32)


class DiffusionController:
    """扩散和流匹配共用的控制器，每步更新观察，队列为空时才重新规划。"""
    def __init__(
        self,
        noise_net,
        stats,
        scheduler,
        device,
        exec_steps=2,
        exec_start=0,
        obs_fn=None,
        inference_steps=None,
    ):
        """
        配置生成策略控制器，初始化观察历史和动作队列。

        输入：
            预测网络、统计量字典、调度器和计算设备。流匹配的调度器为 None。
            obs_fn 可将状态转换为模型观察。
            exec_start 为执行起点下标，exec_steps 为每段连续执行的动作数。
            inference_steps 控制生成一段动作时的网络调用次数。

        初始化结果：将这些配置、两个队列和采样随机数生成器保存在当前控制器中。
        """
        if (exec_start < 0
            or exec_steps < 1
            or exec_start + exec_steps > noise_net.act_horizon
        ):
            raise ValueError("动作执行范围超出预测序列")
        # 1. 保存参数
        self.noise_net = noise_net
        self.stats = stats
        self.scheduler = scheduler
        self.device = device
        # 保存观察和动作执行设置
        self.obs_horizon = stats["obs_horizon"]
        self.obs_fn = obs_fn
        self.exec_start = exec_start
        self.exec_steps = exec_steps
        self.inference_steps = inference_steps
        # 创建观察历史和动作队列
        self.obs_history = deque(maxlen=self.obs_horizon)
        self.action_queue = deque()
        self.rng = torch.Generator(device=device)
        self.reset(seed=0)

    def reset(self, seed=0):
        """用整数种子 seed 重置采样随机数，清空上一场景的观察历史和动作队列。"""
        self.obs_history.clear()
        self.action_queue.clear()
        self.rng.manual_seed(seed)

    def __call__(self, state):
        """
        更新观察历史，仅在动作队列为空时重新规划。

        输入：当前帧的原始状态数组 state (5,)，首次调用时用该帧补齐历史。
        输出：从队首取出的单步动作数组 (2,)，表示 run_episode 将交给环境的目标坐标。
        """
        state = np.asarray(state, dtype=np.float32)
        # 1将环境状态转换为模型需要的观察
        if self.obs_fn is not None:
            obs = self.obs_fn(state)
        else:
            obs = state
        # 1. 每一步都更新观察历史
        if not self.obs_history:
            for _ in range(self.obs_horizon):
                self.obs_history.append(obs.copy())
        else:
            self.obs_history.append(obs.copy())
        # 2. 没有待执行动作时，重新规划
        if not self.action_queue:
            raw_obsseq = np.stack(
                list(self.obs_history),
                axis=0,
            )
            actseq = predict_diffusion_actions(
                self.noise_net,
                self.stats,
                self.scheduler,
                raw_obsseq,
                self.device,
                generator=self.rng,
                inference_steps=self.inference_steps,
            )
            # 3. 选取需要执行的动作加入队列
            start = self.exec_start
            end = start + self.exec_steps
            self.action_queue.extend(actseq[start:end])
        # 取出并删除队列最前面的动作
        action = self.action_queue.popleft()

        return action.copy()
