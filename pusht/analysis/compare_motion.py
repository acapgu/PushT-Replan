"""比较训练示范和评估轨迹。每次只分析重新规划时输出的第一个目标。"""
import argparse
from pathlib import Path
import numpy as np
from pusht.experiments import DATA_DIR


def planning_pairs(states, targets, times):
    """
    在指定决策时刻比较推动器上一步的位移与到新目标的距离。

    输入：
        states 为逐帧状态数组，targets 为逐步目标坐标数组。
        times 是决策时刻的一维整数数组，下标至少为 1，便于读取前一帧。

    输出：两个等长的一维数组 move 和 reach，按 times 顺序记录位移和目标距离，单位为像素。
    """
    pos = states[:, :2]
    move = np.linalg.norm(pos[times] - pos[times - 1], axis=1)
    reach = np.linalg.norm(targets[times] - pos[times], axis=1)
    return move, reach


def pool(pairs):
    """将多条轨迹的 (位移数组, 目标距离数组) 逐项拼接，返回两条按决策时刻对应的一维数组。"""
    # 先逐条轨迹算距离，再合并，避免首尾跨轨迹相减。
    moves, reaches = zip(*pairs)
    return np.concatenate(moves), np.concatenate(reaches)


def expert_pairs(checkpoint):
    """
    按模型存档中的训练集划分和窗口长度选取专家决策时刻。

    输入：扩散模型存档路径 checkpoint。
    输出：两个一维数组，分别记录每次专家决策前的位移和当前推动器到目标的距离。
    """
    import torch
    from pusht.data.data_pipeline import get_episode, load_replay

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ids = saved["metadata"]["train_ids"].tolist()
    cfg = saved["model_config"]
    states, actions, ends = load_replay(DATA_DIR)
    pairs = []
    for episode_id in ids:
        obs, targets = get_episode(states, actions, ends, episode_id)
        # 与训练时的合法窗口一致，当前动作也计入预测长度。
        first = cfg["obs_horizon"] - 1
        last = len(targets) - cfg["act_horizon"]
        if first <= last:
            times = np.arange(first, last + 1)
            pairs.append(planning_pairs(obs, targets, times))
    return pool(pairs)


def rollout_pairs(folder, stride):
    """
    从评估轨迹提取重新规划时的运动数据，跳过没有前一帧的初始时刻。

    输入：评估目录路径 folder 和相邻规划之间的执行步数 stride。
    输出：两个一维数组，分别记录上一步位移和到未裁剪目标的距离，单位为像素。
    """
    pairs = []
    paths = sorted(folder.glob("trajectory_seed_*.npz"))
    if not paths:
        raise FileNotFoundError(f"{folder} 下没有逐局评估轨迹")
    for path in paths:
        with np.load(path) as data:
            states = data["states"]
            targets = data["raw_actions"]
        if len(states) != len(targets) + 1:
            raise ValueError(f"状态和动作长度不匹配，请检查 {path}")
        # 排除没有真实上一帧的第一次规划。
        times = np.arange(stride, len(targets), stride)
        pairs.append(planning_pairs(states, targets, times))
    return pool(pairs)


def report(name, pairs, threshold):
    """
    按上一步位移是否超过阈值分组，比较目标距离。

    输入：组名 name、位移与目标距离数组对 pairs、专家位移第 95 百分位数 threshold。
    输出：打印位移分布、超阈值比例和各组目标距离中位数，无返回值。
    """
    move, reach = pairs
    fast = move > threshold
    print(f"\n{name}，共 {len(move)} 次决策")
    print(f"前一步位移：中位数 {np.median(move):.2f}，P95 {np.percentile(move, 95):.2f}")
    print(f"超过专家 P95 的比例：{fast.mean():.2%}")
    for label, mask in [("未超过", ~fast), ("超过", fast)]:
        if mask.any():
            print(f"  {label}时，目标距离中位数 {np.median(reach[mask]):.2f}，共 {mask.sum()} 次")
        else:
            print(f"  {label}时无样本")


def main():
    """读取扩散模型存档及评估目录，按给定的执行步数比较各组运动统计。"""
    parser = argparse.ArgumentParser(description="比较训练示范和策略轨迹的位移及目标距离")
    parser.add_argument("--checkpoint", type=Path, required=True, help="扩散模型存档路径")
    parser.add_argument("--folders", type=Path, nargs="+", required=True, help="待比较的评估目录")
    parser.add_argument("--stride", type=int, required=True, help="每次规划后连续执行的动作数")
    parser.add_argument("--bc-folder", type=Path, help="可选的行为克隆评估目录")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("执行步数必须为正数")

    # 用训练示范确定阈值，再将同一阈值应用到每组评估轨迹。
    expert = expert_pairs(args.checkpoint)
    threshold = np.percentile(expert[0], 95)
    report("训练示范", expert, threshold)
    for folder in args.folders:
        pairs = rollout_pairs(folder, args.stride)
        report(str(folder), pairs, threshold)

    if args.bc_folder:
        bc_pairs = rollout_pairs(args.bc_folder, stride=1)
        report("行为克隆", bc_pairs, threshold)


if __name__ == "__main__":
    main()
