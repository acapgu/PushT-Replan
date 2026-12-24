from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

def plot_episode(episode_states, episode_idx, output_dir):
    """
    绘制推动器和物块的位置轨迹，并标出推动器的起点和终点。
    输入：状态数组 episode_states (帧数, 5)、示范编号 episode_idx 和输出目录 output_dir。
    输出：保存 PNG 图片，返回图片文件路径 Path。
    """
    output_dir = Path(output_dir)
    # 表示创建保存目录：需要时一起创建上层目录，目录已经存在时可以继续使用。
    output_dir.mkdir(parents=True, exist_ok=True)

    # plt.subplots()：创建画布和绘图区域;figsize=(6, 6)：设置画布大小
    fig, ax = plt.subplots(figsize=(6, 6))
    # 推手的位置轨迹
    ax.plot(episode_states[:, 0], episode_states[:, 1], label="Pusher")
    # 物体位置轨迹的 x、y 数据
    ax.plot(episode_states[:, 2], episode_states[:, 3], label="Block position")
    # scatter() 是 Matplotlib 中绘制散点图（Scatter Plot）的方法。
    # 在轨迹起点画绿色圆点，在轨迹终点画红色叉号
    ax.scatter(episode_states[0, 0], episode_states[0, 1], color="green", label="Pusher start")
    ax.scatter(episode_states[-1, 0], episode_states[-1, 1], color="red", marker="x",label="Pusher end")
    # 设置横坐标轴名称
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    # 设置图表标题
    ax.set_title(f"Episode {episode_idx} Trajectory")
    # 设置 x、y 轴单位长度的显示比例相等
    ax.set_aspect("equal")
    # 显示网格线
    ax.grid(True)
    # 显示图例
    ax.legend()
    plot_path = output_dir / f"episode_{episode_idx}_trajectory.png"
    # fig.savefig(保存路径, dpi=分辨率, bbox_inches=裁剪方式)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    # 关闭指定的 Matplotlib Figure，释放相关的绘图资源
    plt.close(fig)
    return plot_path


def plot_learning_curves(history, output_dir):
    """
    绘制训练损失和验证损失随轮次变化的曲线。
    输入：逐轮记录列表 history 和输出目录 output_dir，每条记录包含 epoch、train_loss 和 val_loss。
    输出：保存 learning_curve.png 并返回图片文件路径 Path。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = []
    train_losses = []
    val_losses = []

    for row in history:
        epochs.append(row["epoch"])
        train_losses.append(row["train_loss"])
        val_losses.append(row["val_loss"])
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(epochs, train_losses, label="Train")
    ax.plot(epochs, val_losses, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized action MSE")
    ax.set_title("Behavior Cloning Learning Curves")
    ax.grid(True)
    ax.legend()

    figure_path = output_dir / "learning_curve.png"
    fig.savefig(
        figure_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)
    return figure_path


def save_rollout_gif(frames, output_path, fps=10):
    """
    将环境按时间顺序渲染的图像保存为循环播放的动画。
    输入：非空图像数组列表 frames、输出文件路径 output_path 和每秒播放帧数 fps。
    输出：保存 GIF 动画，返回动画文件路径 Path。
    """
    if not frames:
        raise ValueError("没有可保存的图像")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images = []
    for frame in frames:
        images.append(Image.fromarray(frame))
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=round(1000 / fps),
        loop=0,
    )

    return output_path
