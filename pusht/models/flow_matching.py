"""
流匹配的两个环节。

训练时，prepare_flow_batch 在噪声和专家动作之间取一个点，让网络学习前进方向和速度。
推理时，sample_flow_actions 从噪声出发，反复预测速度，逐步生成一段动作。
"""

import torch


# 生成过程的时间 t 在 0 到 1 之间。乘以 99 后可以复用 U-Net 原有的时间编码。
# 只有传入网络的时间需要放大，计算插值和每次前进的距离仍然使用原来的时间。
TIME_SCALE = 99.0


def prepare_flow_batch(obsseq, clean_actseq, generator=None):
    """
    为流匹配训练构造一批网络输入和对应的监督目标。

    输入：
        obsseq 为归一化观察，默认形状为 (批大小, 2, 20)。
        clean_actseq 为归一化专家动作，默认形状为 (批大小, 16, 2)。
        generator 为可选的随机数生成器，用来控制噪声和取样时间。

    输出：
        model_inputs 是按网络参数顺序排列的元组 (插值动作, 放大后的时间, 观察)。
        velocity 为目标速度张量，与专家动作形状相同。
    """
    batch_size = len(obsseq)

    # 1. 为每一段专家动作生成一个形状相同的随机起点。
    noise = torch.randn(
        clean_actseq.shape,
        device=clean_actseq.device,
        dtype=clean_actseq.dtype,
        generator=generator,
    )

    # 2. 每个样本随机选一个时刻。这里的时间描述动作生成进度，与环境帧号无关。
    # 例如 t = 0.5 表示从噪声走到了专家动作的中点。
    time = torch.rand(
        batch_size,
        device=clean_actseq.device,
        dtype=clean_actseq.dtype,
        generator=generator,
    )

    # 3. 从起点到终点一共用 1 个时间单位，所以目标速度就是终点减起点。
    velocity = clean_actseq - noise

    # 4. 计算每个样本在时刻 t 的位置。
    # (批大小,) 变为 (批大小, 1, 1)，同一段的 16 个动作和两个坐标共用一个时间。
    time_for_actions = time[:, None, None]
    displacement = time_for_actions * velocity
    mixed_actions = noise + displacement

    # 5. 网络看到的是当前插值动作，训练时要预测的是上面算出的速度。
    model_time = time * TIME_SCALE
    model_inputs = (mixed_actions, model_time, obsseq)
    return model_inputs, velocity


@torch.no_grad()
def sample_flow_actions(model, obsseq, inference_steps, generator=None):
    """
    根据观察从随机噪声出发，用欧拉法逐步生成完整动作序列。

    输入：流匹配网络、归一化观察张量、积分步数和可选的随机数生成器。
    输出：归一化动作张量 (批大小, 预测步数, 动作维度)，默认每个样本有 16 个二维目标。
    """
    if inference_steps < 1:
        raise ValueError("流匹配积分步数必须为正数")

    model.eval()
    batch_size = len(obsseq)

    # 1. 推理时没有专家动作，初始动作序列完全由随机噪声组成。
    action_shape = (batch_size, model.act_horizon, model.act_dim)
    actions = torch.randn(
        action_shape,
        device=obsseq.device,
        dtype=obsseq.dtype,
        generator=generator,
    )

    # 2. 将生成时间从 0 到 1 等分。例如积分 10 步，每次前进 0.1。
    dt = 1.0 / inference_steps
    for step in range(inference_steps):
        # 这一批样本同时前进。new_full 创建与观察相同设备、相同类型的时间张量。
        current_time = step * dt
        model_time = current_time * TIME_SCALE
        time_batch = obsseq.new_full((batch_size,), model_time)

        # 3. 根据当前位置预测速度，再计算这个时间段内的位移。
        velocity = model(actions, time_batch, obsseq)
        displacement = dt * velocity
        actions = actions + displacement

    # 这里只生成整段动作，反归一化和选取执行窗口由 inference.py 负责。
    return actions
