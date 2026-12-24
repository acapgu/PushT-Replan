import torch
from torch import nn


class StepEmbedding(nn.Module):
    """将每个扩散噪声等级转换为一组正弦和余弦特征。	表达噪声等级"""
    def __init__(self, embed_dim=64):
        """按编码维度 embed_dim 创建并保存固定频率。编码维度须为不小于 4 的偶数。"""
        super().__init__()
        if embed_dim < 4 or embed_dim % 2 != 0:
            raise ValueError("嵌入维度必须是大于等于4的偶数")
        # 1. 计算需要生成的频率数量
        half_dim = embed_dim // 2
        # 2. 生成不同的频率
        frequencies = torch.logspace(
            start=0,
            end=-4,
            steps=half_dim,
        )
        self.register_buffer("frequencies", frequencies) # 将频率保存为模型的一部分，但不参与梯度更新

    def forward(self, noise_steps):
        """
        将每个样本的噪声等级编码为一行正弦和余弦特征。

        输入：噪声等级张量 noise_steps (批大小,)。
        输出：特征张量 (批大小, embed_dim)，默认每个样本得到 64 个值。
        """
        # 1. 转换为浮点数，并增加一个维度
        steps = noise_steps.float().unsqueeze(1)
        # 2. 每个噪声等级乘以不同的频率
        angles = steps * self.frequencies
        # 3. 分别计算正弦和余弦
        sin_features = torch.sin(angles)
        cos_features = torch.cos(angles)
        # 4. 将两组特征拼接起来，得到 (B, embed_dim)
        embedding = torch.cat([sin_features, cos_features], dim=1)

        return embedding


class Conv1dBlock(nn.Module):
    """提取动作序列中的局部时间特征。即提取局部运动特征"""
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        num_groups=8,
    ):
        """按输入和输出通道数、卷积核宽度及分组数建立一维卷积、组归一化和激活层。"""
        super().__init__()
        # 1. 一维卷积
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        # 2. 组归一化
        self.norm = nn.GroupNorm(
            num_groups=num_groups,
            num_channels=out_channels,
        )
        # 3. 激活函数
        self.activation = nn.Mish()
    def forward(self, x):
        """
        沿时间轴提取相邻动作的局部特征。

        输入：特征张量 x (批大小, 输入通道数, 时间步数)。
        输出：使用默认卷积核时，返回形状为 (批大小, 输出通道数, 时间步数) 的特征张量。
        """
        # 依次进行卷积、归一化和激活
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)

        return x


class CondResBlock1d(nn.Module):
    """根据观察和噪声等级，条件调制、特征提取、调整通道数量"""
    def __init__(
        self,
        in_channels,
        out_channels,
        cond_dim,
        kernel_size=3,
        num_groups=8,
    ):
        """
        根据通道数、条件维度、卷积核宽度和分组数构建条件残差块。

        条件编码层为每个输出通道生成一对缩放和偏移系数，残差分支对齐通道数。
        """
        super().__init__()
        # 1. 第一个卷积模块.将输入通道转换为输出通道
        self.conv1 = Conv1dBlock(
            in_channels,
            out_channels,
            kernel_size,
            num_groups,
        )
        # 2. 第二个卷积模块，保持通道数量不变
        self.conv2 = Conv1dBlock(
            out_channels,
            out_channels,
            kernel_size,
            num_groups,
        )
        # 3. 每个输出通道需要一个缩放系数和一个偏移量
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_channels * 2),
        )
        # 4. 使残差分支的通道数量与输出一致
        if in_channels == out_channels:
            self.residual_conv = nn.Identity()
        else:
            self.residual_conv = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1,
            )# 残差分支只需要调整通道数量，保持每个时间位置独立。长度为 1 的卷积核只读取当前时间位置的两个坐标，将它们映射为 64 个特征，不混合相邻时间位置。

    def forward(self, x, cond):
        """
        按条件缩放和平移各通道的特征，再与残差分支相加。

        输入：
            x 为序列特征张量 (批大小, 输入通道数, 时间步数)。
            cond 为观察和噪声等级编码拼接成的条件张量 (批大小, 条件维度)。

        输出：融合条件信息的特征张量 (批大小, 输出通道数, 时间步数)。
        """
        # 1. 提取动作特征
        features = self.conv1(x)
        # 2. 根据条件计算调制参数
        params = self.cond_encoder(cond)
        # 3. 将调制参数分成两部分
        scale, bias = torch.chunk(params, 2, dim=1)
        # 4. 增加时间维度，便于广播
        scale = scale.unsqueeze(-1)
        bias = bias.unsqueeze(-1)
        # 5. 进行条件调制
        features = features * scale + bias
        # 6. 再次提取特征
        features = self.conv2(features)
        # 7. 计算残差分支
        residual = self.residual_conv(x)
        # 8. 合并两个分支
        return features + residual

class Downsample1d(nn.Module):
    """将偶数长度的特征序列减半。"""
    def __init__(self, channels):
        """按给定通道数 channels 创建步长为 2 的一维卷积，保留通道数。"""
        super().__init__()
        # 保持通道数量不变，将时间长度减半
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    def forward(self, x):
        """将特征张量 (批大小, 通道数, 时间步数) 沿时间轴压缩到原长度的一半，奇数向上取整。"""
        x = self.conv(x)
        return x


class Upsample1d(nn.Module):
    """将动作特征序列的长度扩大一倍。"""
    def __init__(self, channels):
        """按给定通道数 channels 创建一维转置卷积，用于恢复时间分辨率。"""
        super().__init__()
        # 保持通道数量不变，将时间长度扩大一倍
        self.conv = nn.ConvTranspose1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=4,
            stride=2,
            padding=1,
        )

    def forward(self, x):
        """输入特征张量 (批大小, 通道数, 时间步数)，返回时间长度翻倍、通道数不变的张量。"""
        x = self.conv(x)
        return x


class CondUnet1d(nn.Module):
    """共用的一维条件网络。扩散任务预测噪声，流匹配任务预测速度。"""
    def __init__(
        self,
        obs_dim=20,
        act_dim=2,
        obs_horizon=2,
        act_horizon=16,
        embed_dim=64,
    ):
        """
        按观察和动作的维度、序列长度及噪声编码维度构建条件一维 U-Net。

        保存动作维度和预测步数，供采样时确定初始噪声形状。预测步数须为 4 的倍数。
        """
        super().__init__()
        # 保存反向采样时需要的动作维度和序列长度
        self.act_dim = act_dim
        self.act_horizon = act_horizon
        # 两次下采样要求序列长度能够被4整除
        if act_horizon % 4 != 0:
            raise ValueError("动作序列长度需要是4的倍数")
        # 1. 创建扩散步编码器
        self.step_encoder = nn.Sequential(
            StepEmbedding(embed_dim),
            nn.Linear(embed_dim, 4 * embed_dim),    # 4为超参数，目的是将噪声等级的特征维度扩展到更高的维度，以便在后续的网络中提供更多的信息和表达能力。
            nn.Mish(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        # 2. 计算条件向量维度， 观察特征与扩散步特征拼接后的维度
        cond_dim = obs_dim * obs_horizon + embed_dim
        # 3. 编码器，逐渐缩短序列并增加通道数量
        self.enc1 = CondResBlock1d(act_dim, 64, cond_dim)
        self.down1 = Downsample1d(64)
        self.enc2 = CondResBlock1d(64, 128, cond_dim)
        self.down2 = Downsample1d(128)
        # 4. 中间层，提取更大时间范围内的特征
        self.mid1 = CondResBlock1d(128, 256, cond_dim)
        self.mid2 = CondResBlock1d(256, 256, cond_dim)
        # 5. 解码器，恢复序列长度并融合编码器特征
        self.up2 = Upsample1d(256)
        self.dec2 = CondResBlock1d(256+128, 128, cond_dim)
        self.up1 = Upsample1d(128)
        self.dec1 = CondResBlock1d(128+64, 64, cond_dim)
        # 6. 每个动作坐标对应一个输出值，具体含义由训练目标决定。
        self.output_conv = nn.Conv1d(64, act_dim, kernel_size=1)

    def forward(self, noisy_actseq, noise_steps, obsseq):
        """
        根据观察历史和生成时刻，对整段动作逐坐标做预测。

        输入：
            默认配置下，noisy_actseq 为带噪动作张量 (批大小, 16, 2)。
            noise_steps 为形状 (批大小,) 的扩散等级或缩放后的连续流匹配时刻。
            obsseq 为归一化关键点观察张量 (批大小, 2, 20)。

        输出：与 noisy_actseq 同形的噪声或速度张量。
        """
        # 1. 生成条件向量，计算扩散步特征，并与环境观察拼接
        step_features = self.step_encoder(noise_steps)
        obs_flat = obsseq.flatten(start_dim=1)
        cond = torch.cat([obs_flat, step_features], dim=1)
        # 2. 调整动作序列排列顺序，将 (B, 16, 2) 转换为 (B, 2, 16)
        x = noisy_actseq.transpose(1,2)
        # 3. 编码阶段，保存下采样前的特征
        skip1 = self.enc1(x, cond)
        x = self.down1(skip1)
        skip2 = self.enc2(x, cond)
        x = self.down2(skip2)
        # 4. 中间层
        x = self.mid1(x, cond)
        x = self.mid2(x, cond)
        # 5. 第一次上采样和拼接，恢复到8个时间位置
        x = self.up2(x)
        x = torch.cat([x, skip2], dim=1)
        x = self.dec2(x, cond)
        # 6. 第二次上采样和拼接，恢复到16个时间位置
        x = self.up1(x)
        x = torch.cat([x, skip1], dim=1)
        x = self.dec1(x, cond)
        # 7. 恢复为 (批大小, 预测步数, 动作维度)。
        prediction = self.output_conv(x)
        return prediction.transpose(1, 2)


# if __name__ == "__main__":
#     model = CondUnet1d()
#     noisy_actseq = torch.randn(4, 16, 2)
#     noise_steps = torch.randint(0, 100, (4,))
#     obsseq = torch.randn(4, 2, 20)
#     noise_pred = model(
#         noisy_actseq,
#         noise_steps,
#         obsseq,
#     )
#     print("预测噪声形状：", noise_pred.shape)
#     total_params = 0
#     for param in model.parameters():
#         total_params += param.numel()
#     print("模型参数数量：", total_params)
