from torch import nn
import torch


def make_mlp(input_dim, output_dim, hidden_dim):
    """按输入维度、输出维度和隐藏层宽度创建网络，返回含两个隐藏层的 nn.Sequential。"""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )

class BCPolicy(nn.Module):
    """根据归一化后的状态，预测归一化后的动作。"""
    def __init__(
        self,
        obs_dim=5,
        action_dim=2,
        hidden_dim=128,
    ):
        """按状态维度、动作维度和隐藏层宽度创建单步预测网络，保存在 self.net 中。"""
        # 调用父类 nn.Module 的构造函数，准备好 PyTorch 管理模型所需的内部结构
        super().__init__()

        self.net = make_mlp(
            input_dim=obs_dim,
            output_dim=action_dim,
            hidden_dim=hidden_dim,
        )

    def forward(self, observation):
        """
        根据每帧状态预测对应的单步动作。

        输入：归一化状态张量 observation，默认形状为 (批大小, 5)。
        输出：归一化目标坐标张量，默认形状为 (批大小, 2)。
        """
        predicted_actions = self.net(observation)
        return predicted_actions



class NoisePredictor(nn.Module):
    """根据观察、带噪动作和噪声等级，预测动作中的噪声。"""
    def __init__(
        self,
        obs_dim,
        act_dim,
        obs_horizon,
        act_horizon,
        num_steps,
        hidden_dim=128,
    ):
        """
        根据观察和动作的维度、序列长度及隐藏层宽度构建噪声预测网络。
        保存预测步数、动作维度和噪声等级总数，供前向计算时恢复形状和缩放等级。
        """
        super().__init__()
        self.act_horizon = act_horizon
        self.act_dim = act_dim
        self.num_steps = num_steps
        # 计算网络输入输出维度
        input_dim = (
            obs_horizon * obs_dim
            + act_horizon * act_dim
            + 1
        )
        output_dim = act_horizon * act_dim
        # 创建 MLP 网络
        self.net = make_mlp(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
        )

    def forward(self, noisy_actseq, noise_steps, obsseq):
        """
        结合观察历史和噪声等级，预测动作序列各分量中的噪声。
        输入：
            noisy_actseq 为带噪动作张量 (批大小, 预测步数, 动作维度)。
            noise_steps 为噪声等级张量 (批大小,)，每条序列对应一个等级。
            obsseq 为归一化观察张量 (批大小, 观察步数, 观察维度)。
        输出：与 noisy_actseq 同形的预测噪声张量。
        """
        batch_size = obsseq.shape[0]
        # 保留样本维，将观察展开成 (B, 10)
        obs_flat = obsseq.flatten(start_dim=1)
        # 将带噪动作展开成 (B, 8)
        noisy_flat = noisy_actseq.flatten(start_dim=1)
        # 将等级整理成 (B, 1)，数值转换到0～1
        noise_level = noise_steps.to(
            dtype=obsseq.dtype
        ).unsqueeze(1)
        noise_level = noise_level / (self.num_steps - 1)
        # 按列拼接，得到 (B, 19)
        net_input = torch.cat([obs_flat, noisy_flat, noise_level], dim=1)
        # 网络先预测一行噪声，再恢复序列形状
        pred_flat = self.net(net_input)
        # 将预测的噪声展开成 (B, 4, 2)
        noise_pred = pred_flat.reshape(
            batch_size,
            self.act_horizon,
            self.act_dim,
        )
        return noise_pred
