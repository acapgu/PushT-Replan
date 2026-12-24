import numpy as np
import torch
from torch.utils.data import Dataset

def fit_normalizer(data):
    """
    按特征列计算标准化参数。

    输入：训练数据数组 (帧数, 特征数)。
    输出：均值 mean 和标准差 std，均为形状 (特征数,) 的数组，标准差下限为 1e-6。
    """
    #将 data 转换为 NumPy 数组，并将其中的数据类型统一为 32 位浮点数
    #如果 data 本来就是符合要求的 NumPy 数组，asarray() 通常不会重新复制数据，这也是它与 np.array() 的一个区别
    data = np.asarray(data, dtype=np.float32)
    mean = np.mean(data, axis=0)  # 每列均值
    std = np.std(data, axis=0)    # 每列标准差
    # 每个标准差与 0.000001 比较，取较大的那个，避免除零
    std = np.maximum(std, 1e-6)
    return mean, std


def fit_limits(data):
    """
    按特征列计算范围归一化所需的中心和缩放量。

    输入：非空训练数组 (帧数, 特征数)，所有元素必须为有限值。

    输出：
        center 和 scale 为形状 (特征数,) 的数组，分别表示每列的范围中点和半宽。
        跨度小于 1e-4 的列改用最小值作中心、1 作缩放量。
    """
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or data.size == 0:
        raise ValueError("请输入非空二维数组")
    if not np.isfinite(data).all():
        raise ValueError("训练数据中有非有限数值")
    # 1. 计算每一列的最小值和最大值
    low = np.min(data, axis=0)
    high = np.max(data, axis=0)
    # 2. 计算每一列的变化范围
    span = high - low
    # 3. 判断每个特征的取值范围是否小于0.0001,哪些列的变化范围过小
    small = span < 1e-4
    # 4. 计算中心  np.where(条件, 条件成立时选择的值, 条件不成立时选择的值)
    center = np.where(
        small,
        low,
        (high + low) / 2,
    )
    # 5. 计算缩放量
    scale = np.where(
        small,
        1.0,
        span/2,
    )

    return center, scale


def normalize(data, center, scale):
    """
    按最后一维逐个特征归一化。

    输入：单帧、序列或批次数组 data，以及每个特征的中心 center 和缩放量 scale。
    输出：与 data 同形的 NumPy 数组，保留超出训练范围的值。
    """
    data = np.asarray(data, dtype=np.float32)
    return (data - center) / scale


def denormalize(data, center, scale):
    """
    将归一化数据还原到原始尺度。

    输入：归一化数组 data，以及每个特征的中心 center 和缩放量 scale。
    输出：与 data 同形的 NumPy 数组，数值已还原为原始单位。
    """
    data = np.asarray(data, dtype=np.float32)
    return data * scale + center


def keypoint_obs(states, keypoints):
    """
    按帧拼接物块关键点和推动器位置，生成 20 维观察。

    输入：
        states 为状态数组 (帧数, 5)。
        keypoints 为物块关键点坐标数组 (帧数, 9, 2)。

    输出：float32 数组 (帧数, 20)，前 18 列为 9 对关键点坐标，最后两列为推动器位置。
    """
    # 得到数据一共有多少帧
    n = len(states)
    if states.shape != (n, 5) or keypoints.shape != (n, 9, 2):
        raise ValueError(
            f"形状不匹配 {states.shape}, {keypoints.shape}"
        )
    # 将每帧的9个二维关键点展开成18个数字
    points = keypoints.reshape(n, 18)
    # 提取每帧的推动器位置
    pusher = states[:, :2]
    # 将关键点和推动器位置按列拼接
    obs = np.concatenate([points, pusher],axis=1,)
    return obs.astype(np.float32)


class StateActionDataset(Dataset):
    """自定义 PyTorch 数据集类，用于存储状态和动作数据。"""
    def __init__(self, X, Y):
        """将样本数相同的观察 X 和动作 Y 保存为 CPU 上的 float32 张量，保留原有形状。"""
        if len(X) != len(Y):
            raise ValueError("状态与动作的样本数量必须一致")
        # 把数据转换成 PyTorch 张量；这里显式使用 float32，先保存在 CPU 上
        self.X = torch.as_tensor(X, dtype=torch.float32, device="cpu")
        self.Y = torch.as_tensor(Y, dtype=torch.float32, device="cpu")
    def __len__(self):
        """返回数据集中的样本总数，即观察张量第一维的长度。"""
        return len(self.X)
    # __getitem__ 方法是 PyTorch Dataset 类的一个关键方法，它定义了如何根据索引获取数据样本。
    def __getitem__(self, index):
        """
        按样本下标取出对应的观察和动作。

        输入：单个整数下标 index。
        输出：含 obs 和 action 两个张量的字典。单个关键点样本的形状分别为 (2, 20) 和 (16, 2)。
        """
        return {
            "obs": self.X[index],
            "action": self.Y[index],
        }
