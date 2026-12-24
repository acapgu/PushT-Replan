from pathlib import Path
import numpy as np
import zarr
from torch.utils.data import DataLoader
from pusht.data.dataset import (
    StateActionDataset,
    fit_limits,
    fit_normalizer,
    keypoint_obs,
    normalize,
)


def perturb_actions(actions, ends, train_ids, noise_std, shift, seed):
    """
    只修改训练示范的动作标签，模拟标注抖动或观察与指令的时间错位。

    输入：原始目标坐标 (总帧数, 2)、结束下标、训练编号、噪声标准差（像素）、
        错位帧数和独立随机种子。正数表示给当前观察配上未来的动作。
    输出：与原数组同形的副本。示范边缘重复首末动作，不跨轨迹取样。
    """
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("动作噪声标准差必须是非负有限数")
    if noise_std and shift:
        raise ValueError("单因素实验请分别设置动作噪声或时间错位")

    rng = np.random.default_rng(seed)
    changed = actions.copy()
    for idx in train_ids:
        start = ends[idx - 1] if idx else 0
        end = ends[idx]
        if shift:
            ids = np.clip(np.arange(start, end) + shift, start, end - 1)
            changed[start:end] = actions[ids]
        elif noise_std:
            # 同一帧可能出现在多个窗口中。先扰动整条示范，再切窗，避免标签彼此矛盾。
            changed[start:end] += rng.normal(0, noise_std, changed[start:end].shape)
    return changed


def prepare_keypoint_data(
    data_dir,
    batch_size=64,
    train_ratio=0.8,
    split_seed=42,
    *,
    action_noise_std=0.0,
    action_shift=0,
    quality_seed=2026,
):
    """
    为条件 U-Net 准备按整条示范划分的关键点序列。
    输入：数据目录、批大小、划分参数和可选的训练动作扰动设置。
    输出：
        train_loader、val_loader 分别提供训练批和验证批。
        每批字典含归一化张量 obs (批大小, 2, 20) 和 action (批大小, 16, 2)。
        metadata 字典保存示范编号、归一化参数、执行窗口和原始观察样例。
    """
    obs_steps = 2     # 观察最近 2 帧，包含当前帧
    pred_steps = 16   # 预测 16 步动作
    exec_steps = 8    # 每次规划后执行 8 步动作

    # 1. 读取完整回放。每帧有 20 个观察特征和 2 个动作坐标。
    obs, actions, ends = load_replay(data_dir, use_keypoints=True)

    # 2. 按整条示范划分，保证同一条示范只出现在一个集合里。
    train_ids, val_ids = split_episode_ids(
        len(ends),
        train_ratio=train_ratio,
        seed=split_seed,
    )

    # 3. 只用训练集的逐帧数据计算归一化参数。
    train_obs, train_act = collect_samples(obs, actions, ends, train_ids)
    x_center, x_scale = fit_limits(train_obs)
    y_center, y_scale = fit_limits(train_act)

    # 各组共用干净训练集的归一化参数，验证集始终保留原始标签。
    train_actions = perturb_actions(
        actions, ends, train_ids, action_noise_std, action_shift, quality_seed
    )
    # 4. ends 对应完整回放，切窗时保留原来的帧编号。
    # 训练和验证采用相同的窗口规则，验证始终使用未修改的 actions。
    train_obs_seq, train_act_seq = collect_windows(
        obs, train_actions, ends, train_ids,
        window_fn=aligned_windows,
        obs_steps=obs_steps,
        pred_steps=pred_steps,
        exec_steps=exec_steps,
    )
    val_obs_seq, val_act_seq = collect_windows(
        obs, actions, ends, val_ids,
        window_fn=aligned_windows,
        obs_steps=obs_steps,
        pred_steps=pred_steps,
        exec_steps=exec_steps,
    )

    # 5. 将观察和动作配成一组，交给 make_loaders 归一化并分批。
    # 一批观察的形状为 (批大小, 2, 20)，动作的形状为 (批大小, 16, 2)。
    train_loader, val_loader = make_loaders(
        train=(train_obs_seq, train_act_seq),
        val=(val_obs_seq, val_act_seq),
        obs_stats=(x_center, x_scale),
        act_stats=(y_center, y_scale),
        batch_size=batch_size,
    )

    # 6. 保存归一化参数、时间窗口设置和前 8 条未归一化的验证观察。
    # 第 0 个动作对应上一帧，实际执行的 8 个动作对应切片 [1:9]。
    exec_start = obs_steps - 1
    reference_obs = val_obs_seq[:8].copy()
    metadata = {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "x_center": x_center,
        "x_scale": x_scale,
        "y_center": y_center,
        "y_scale": y_scale,
        "observation_horizon": obs_steps,
        "action_horizon": pred_steps,
        "exec_start": exec_start,
        "exec_steps": exec_steps,
        "reference_obs": reference_obs,
    }
    return train_loader, val_loader, metadata


def load_replay(data_dir, *, use_keypoints=False):
    """
    从指定目录下唯一的 .zarr 回放中按时间顺序读取示范。
    输出：
        obs 为状态数组 (总帧数, 5)，启用关键点时为 (总帧数, 20)。
        actions 为目标坐标数组 (总帧数, 2)，每行是推动器的目标位置 (x, y)。
        ends 为一维整数数组，每项是对应示范的结束下标，切片时不含该下标。
    """
    data_dir = Path(data_dir)
    matches = list(data_dir.rglob("*.zarr"))
    if len(matches) != 1:
        raise RuntimeError("请确认数据目录内只有一份 .zarr 回放")

    root = zarr.open_group(str(matches[0]), mode="r")
    states = root["data"]["state"][:]
    actions = root["data"]["action"][:]
    ends = root["meta"]["episode_ends"][:]

    if use_keypoints:
        # 每帧 9 个关键点的坐标，加上推动器的两个坐标。
        keypoints = root["data"]["keypoint"][:]
        obs = keypoint_obs(states, keypoints)
    else:
        obs = states
    return obs, actions, ends


def split_episode_ids(n_episodes, train_ratio=0.8, seed=42):
    """
    按完整示范随机划分训练集和验证集。
    输入的n_episodes为示范总数。输出两个一维整数数组 train_ids 和 val_ids，示范编号。
    """
    rng = np.random.default_rng(seed)
    episode_ids = rng.permutation(n_episodes)
    n_train = int(n_episodes * train_ratio)

    if not 0 < n_train < n_episodes:
        raise ValueError("训练集和验证集都需要至少一条示范")

    train_ids = episode_ids[:n_train]
    val_ids = episode_ids[n_train:]
    return train_ids, val_ids


def get_episode(obs, actions, ends, episode_idx):
    """
    按编号从完整回放中截取一条示范。
    输入：观察数组 obs、动作数组 actions、各示范的结束下标 ends 和示范编号 episode_idx。
    输出：该示范的观察数组 (帧数, 观察维度) 和目标坐标数组 (帧数, 2)。
    """
    if episode_idx == 0:
        start = 0
    else:
        start = ends[episode_idx - 1]

    end = ends[episode_idx]
    episode_obs = obs[start:end]
    episode_act = actions[start:end]
    return episode_obs, episode_act


def collect_samples(obs, actions, ends, ids):
    """
    按示范编号的顺序拼接原始帧，提供训练帧供统计特征或训练单步策略使用。
    输入：完整回放的 obs、actions、ends 数组和选中的示范编号序列 ids。
    输出：逐帧对应的观察数组 (选中总帧数, 观察维度) 和动作数组 (选中总帧数, 2)。
    """
    obs_parts = []
    act_parts = []

    for episode_idx in ids:
        episode_obs, episode_act = get_episode(obs, actions, ends, episode_idx)
        obs_parts.append(episode_obs)
        act_parts.append(episode_act)

    # 沿帧数这一维拼接。例如 (161, 20) 和 (118, 20) 拼成 (279, 20)。
    all_obs = np.concatenate(obs_parts, axis=0)
    all_act = np.concatenate(act_parts, axis=0)
    return all_obs, all_act


def aligned_windows(
    obs,
    actions,
    obs_steps=2,
    pred_steps=16,
    exec_steps=8,
):
    """
    从单条示范中滑动取样，越界时重复首帧或末帧。
    输入的obs_steps、pred_steps、exec_steps 分别为观察、预测和执行步数。
    每次输出：
    obs_seq 和 act_seq 从同一帧开始，默认关键点配置下形状为 (2, 20) 和 (16, 2)
    每行动作是目标坐标 (x, y)，当前帧对应 act_seq[obs_steps - 1]
    """
    n = len(actions)
    if len(obs) != n:
        raise ValueError("观察与动作长度不一致")
    if min(obs_steps, pred_steps, exec_steps) < 1:
        raise ValueError("请检查观察、预测和执行长度")
    if obs_steps - 1 + exec_steps > pred_steps:
        raise ValueError("请检查观察、预测和执行长度")

    # 1. 默认配置下，开头最多补 1 帧，结尾最多补 exec_steps - 1 帧。
    left_pad = obs_steps - 1
    right_pad = exec_steps - 1
    first_start = -left_pad
    last_start = n - pred_steps + right_pad

    # 2. 每次向后移动一帧，生成一个窗口。
    for start in range(first_start, last_start + 1):
        # np.arange()：生成等间隔数值序列,np.arange(start, stop, step)
        ids = np.arange(start, start + pred_steps)
        # 超出本条示范的部分，重复读取第一帧或最后一帧。
        # np.clip(数组, 最小允许值, 最大允许值)
        # 小于最小值：替换为最小值.大于最大值：替换为最大值
        ids = np.clip(ids, 0, n - 1)

        # 默认只取前 2 帧观察，动作保留完整的 16 步。
        obs_ids = ids[:obs_steps]
        obs_seq = obs[obs_ids]
        act_seq = actions[ids]
        # yield 返回一个值之后并不会彻底结束函数，而是暂停执行等待下一次取值，然后从刚才暂停的位置继续执行
        yield obs_seq, act_seq


def mlp_windows(obs, actions, obs_steps, pred_steps):
    """
    为扩散 MLP 提取完整窗口，动作从最后一帧观察对应的时刻开始。
    输入：单条示范的状态数组 (帧数, 5)、动作数组 (帧数, 2)、观察步数和预测步数。
    每次产出：历史状态数组 (obs_steps, 5) 和目标坐标数组 (pred_steps, 2)。
    """
    if min(obs_steps, pred_steps) < 1:
        raise ValueError("观察和预测长度必须为正数")
    first_t = obs_steps - 1
    last_t = len(actions) - pred_steps

    for t in range(first_t, last_t + 1):
        # 观察以当前帧 t 结束，动作从当前帧 t 开始。
        obs_start = t - obs_steps + 1
        obs_end = t + 1
        act_end = t + pred_steps
        obs_seq = obs[obs_start:obs_end]
        act_seq = actions[t:act_end]
        yield obs_seq, act_seq


def collect_windows(obs, actions, ends, ids, window_fn, **steps):
    """
    逐条示范切窗，再沿样本维堆叠，确保窗口不会跨越示范边界。
    输入：
        obs、actions、ends 为完整回放数组，ids 为选中的示范编号。
        window_fn 为切窗函数，steps 中的步数参数会传给它。
    输出：观察数组 (窗口数, 观察步数, 观察维度) 和动作数组 (窗口数, 预测步数, 2)。
    """
    obs_seqs = []
    act_seqs = []
    # 1. 外层循环每次只取一条示范，窗口不会跨越示范边界。
    for episode_idx in ids:
        episode_obs, episode_act = get_episode(obs, actions, ends, episode_idx)
        # 2. window_fn 是传进来的切窗口函数，**steps 将窗口长度按参数名传给它。
        # 主线调用 aligned_windows，5 维扩散基线调用 mlp_windows。
        windows = window_fn(episode_obs, episode_act, **steps)
        for obs_seq, act_seq in windows:
            obs_seqs.append(obs_seq)
            act_seqs.append(act_seq)

    if not obs_seqs:
        raise ValueError("没有可用的窗口，请检查示范长度和窗口配置")
    # 3. 在最前面增加样本维。例如 N 条 (2, 20) 的观察序列得到 (N, 2, 20)。
    # np.stack() 的作用是将多个形状相同的数组堆叠起来，并增加一个新的维度。
    all_obs_seqs = np.stack(obs_seqs, axis=0)
    all_act_seqs = np.stack(act_seqs, axis=0)
    return all_obs_seqs, all_act_seqs


def make_loaders(train, val, obs_stats, act_stats, batch_size):
    """
    用训练集统计量归一化两组样本并分批，仅打乱训练集顺序。

    输入：
        train 和 val 各为一对观察、动作数组，batch_size 指定每批最多取多少个样本。
        obs_stats 和 act_stats 分别提供观察和动作的 (中心, 缩放量)。

    输出：训练和验证 DataLoader，每批是含 obs 和 action 两个 float32 张量的字典。
    """
    x_center, x_scale = obs_stats
    y_center, y_scale = act_stats

    def make_loader(samples, shuffle):
        """将一对观察和动作数组归一化，返回按 shuffle 设置取样顺序的 DataLoader。"""
        # 1. 取出这一组样本中的观察和动作，分别归一化。
        obs, actions = samples
        obs_norm = normalize(obs, x_center, x_scale)
        act_norm = normalize(actions, y_center, y_scale)
        # 2. Dataset 提供单个样本，DataLoader 负责按批读取。
        dataset = StateActionDataset(obs_norm, act_norm)
        # DataLoader将数据集中的样本按照指定的批量大小组织起来，供模型训练时使用。
        #
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,# 是否打乱样本顺序
        )
        return loader

    train_loader = make_loader(train, shuffle=True)
    val_loader = make_loader(val, shuffle=False)
    return train_loader, val_loader


# 以下三个函数供 5 维基线使用。
def _baseline_loaders(train, val, train_ids, val_ids, batch_size, *, train_frames):
    """
    用训练集原始帧的均值和标准差处理基线模型的样本。

    输入：训练和验证样本对、对应示范编号、批大小，以及训练集原始帧对 train_frames。
    输出：训练和验证 DataLoader，以及保存示范编号、统计量和原始验证样例的 metadata 字典。
    """
    train_obs, train_act = train_frames
    x_mean, x_std = fit_normalizer(train_obs)
    y_mean, y_std = fit_normalizer(train_act)

    train_loader, val_loader = make_loaders(
        train=train,
        val=val,
        obs_stats=(x_mean, x_std),
        act_stats=(y_mean, y_std),
        batch_size=batch_size,
    )

    val_obs, _ = val
    metadata = {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "reference_raw_states": val_obs[:8].copy(),
    }
    return train_loader, val_loader, metadata


def prepare_bc_data(data_dir, batch_size=64, train_ratio=0.8, split_seed=42):
    """
    为行为克隆准备单帧状态和对应的推动器目标位置。

    输入：回放目录、批大小、训练集比例和划分随机种子。

    输出：
        训练和验证 DataLoader，以及记录划分和统计量的 metadata 字典。
        每批含标准化张量 obs (批大小, 5) 和 action (批大小, 2)。
    """
    obs, actions, ends = load_replay(data_dir)
    train_ids, val_ids = split_episode_ids(
        len(ends), train_ratio=train_ratio, seed=split_seed
    )

    train = collect_samples(obs, actions, ends, train_ids)
    val = collect_samples(obs, actions, ends, val_ids)

    # 行为克隆的训练样本本身就是逐帧数据，可以直接用来计算统计量。
    return _baseline_loaders(
        train, val, train_ids, val_ids, batch_size,
        train_frames=train,
    )


def prepare_mlp_data(
    data_dir,
    batch_size=64,
    train_ratio=0.8,
    split_seed=42,
    *,
    obs_steps=2,
    pred_steps=4,
):
    """
    为扩散 MLP 准备历史状态和从当前帧开始的动作序列。

    输入：回放目录、批大小、训练集比例、划分随机种子、观察步数和预测步数。

    输出：
        训练和验证 DataLoader，以及记录划分和逐帧统计量的 metadata 字典。
        每批含标准化张量 obs (批大小, obs_steps, 5) 和 action (批大小, pred_steps, 2)。
    """
    obs, actions, ends = load_replay(data_dir)
    train_ids, val_ids = split_episode_ids(
        len(ends), train_ratio=train_ratio, seed=split_seed
    )

    train_frames = collect_samples(obs, actions, ends, train_ids)
    train = collect_windows(
        obs, actions, ends, train_ids,
        window_fn=mlp_windows,
        obs_steps=obs_steps,
        pred_steps=pred_steps,
    )
    val = collect_windows(
        obs, actions, ends, val_ids,
        window_fn=mlp_windows,
        obs_steps=obs_steps,
        pred_steps=pred_steps,
    )

    return _baseline_loaders(
        train, val, train_ids, val_ids, batch_size,
        train_frames=train_frames,
    )
