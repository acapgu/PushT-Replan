import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler


def make_scheduler(num_steps=100, config=None, clip_range=None, sampler="ddpm"):
    """
    创建或恢复扩散调度器，供训练加噪和推理去噪使用。

    输入：
        新建时用 num_steps 指定噪声等级数，恢复时传入配置字典 config。
        恢复时可传正数 clip_range，限制每步估计的干净动作的绝对值。

    输出：DDPM 训练调度器，或从同一训练配置恢复的 DDPM / DDIM 采样调度器。
    """
    if sampler not in ("ddpm", "ddim"):
        raise ValueError("扩散采样器必须是 ddpm 或 ddim")
    if sampler == "ddim" and config is None:
        raise ValueError("DDIM 需要已训练的扩散模型配置")

    options = {}
    if clip_range is not None:
        if config is None or clip_range <= 0:
            raise ValueError("采样裁剪需要训练配置，且裁剪范围必须大于 0")
        options.update(clip_sample=True, clip_sample_range=clip_range)

    if config is not None:
        # 两个采样器沿用相同的训练噪声日程。DDIM 默认 eta=0，不额外注入噪声。
        cls = DDIMScheduler if sampler == "ddim" else DDPMScheduler
        return cls.from_config(config, **options)

    return DDPMScheduler(
        num_train_timesteps=num_steps,
        # squaredcos_cap_v2 是一种余弦调度，噪声在开始和结束阶段变化平缓，中间阶段变化较快，通常比线性调度更有利于保留图像结构
        beta_schedule="squaredcos_cap_v2",   # Beta 调度策略，决定了噪声强度随步数变化的曲线
        # 定义模型输出代表什么。epsilon 表示模型预测的是噪声本身（即加进去的随机噪声）
        prediction_type="epsilon",
        # 是否对预测出的样本进行裁剪
        clip_sample=False,
    )


def make_noisy_actions(clean_actseq, scheduler, generator=None):
    """
    为每条动作序列随机选择一个噪声等级并添加高斯噪声。

    输入：
        clean_actseq 为归一化的干净动作张量 (批大小, 预测步数, 动作维度)。
        scheduler 控制加噪规则，generator 是可选的随机数生成器。

    输出：
        noisy_actseq 为带噪动作张量，形状与 clean_actseq 相同。
        noise 为采样的标准高斯噪声，与动作同形，用作训练答案。
        noise_steps 为整数张量 (批大小,)，每条序列对应一个噪声等级。
    """
    # 1. 为每个动作坐标生成随机噪声
    noise = torch.randn(
        clean_actseq.shape,
        dtype=clean_actseq.dtype,
        device=clean_actseq.device,
        generator=generator,
    )
    # 2. 为每条动作序列随机选择一个噪声等级
    noise_steps = torch.randint(
        # 从 [0, num_train_timesteps) 区间内均匀随机抽取一批整数
        high=scheduler.config.num_train_timesteps,
        size=(clean_actseq.shape[0],),
        device=clean_actseq.device,
        generator=generator,
    )
    # 3. 根据对应等级，将干净动作和噪声混合
    noisy_actseq = scheduler.add_noise(clean_actseq, noise, noise_steps)
    return noisy_actseq, noise, noise_steps


def prepare_noise_batch(obsseq, clean_actseq, scheduler, generator=None):
    """
    把一批观察和动作序列整理为噪声预测网络的输入和训练答案。
    输出：
        model_inputs 是按网络参数顺序排列的元组 (带噪动作, 噪声等级, 观察序列)。
        noise 是与 clean_actseq 同形的噪声张量，用于计算预测损失。
    """
    noisy_actseq, noise, noise_steps = make_noisy_actions(
        clean_actseq, scheduler, generator=generator
    )
    model_inputs = (noisy_actseq, noise_steps, obsseq)
    return model_inputs, noise

# 关闭梯度，推理模式，省内存
@torch.no_grad()
def sample_actions(noise_net, scheduler, obsseq, generator=None, inference_steps=None):
    """
    从随机噪声逐步去噪，为每段观察生成完整动作序列。
    输入：
        noise_net 为噪声预测网络，scheduler 控制每一步的去噪更新。
        obsseq 为归一化观察张量 (批大小, 观察步数, 观察维度)，generator 可控制随机采样。
        inference_steps 为一次规划调用网络的次数，省略时沿用完整训练步数。
    输出：归一化动作张量 (批大小, 预测步数, 动作维度)，由 predict_diffusion_actions 还原坐标。
    """
    noise_net.eval()
    batch_size = obsseq.shape[0]

    # 1. 从标准高斯噪声开始生成动作序列
    actseq = torch.randn(
        (batch_size, noise_net.act_horizon, noise_net.act_dim),
        device=obsseq.device,
        dtype=obsseq.dtype,
        generator=generator,# generator 用于控制随机性，保证可复现
    )

    # 2. 采样可以跳步，但传给网络的仍是训练时的噪声等级。
    train_steps = scheduler.config.num_train_timesteps
    if inference_steps is None:
        inference_steps = train_steps
    if not 1 <= inference_steps <= train_steps:
        raise ValueError(f"扩散采样步数应在 1 到 {train_steps} 之间")
    scheduler.set_timesteps(inference_steps)

    for step in scheduler.timesteps:
        # 同一步内，整批样本使用相同的噪声等级
        noise_steps = torch.full(
            (batch_size,), int(step), device=obsseq.device
        )
        noise_pred = noise_net(actseq, noise_steps, obsseq)

        step_result = scheduler.step(
            model_output=noise_pred,
            timestep=step,
            sample=actseq,
            generator=generator,
        )
        actseq = step_result.prev_sample

    return actseq
