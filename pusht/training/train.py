import csv
import math
from pusht.experiments import DATA_DIR, create_run
import torch
from torch import nn
from pusht.data.data_pipeline import prepare_bc_data
from pusht.training.engine import train_one_epoch, evaluate
from pusht.models.model import BCPolicy
from pusht.visualization import plot_learning_curves
from pusht.evaluation.inference import load_policy

def save_checkpoint(
    path,
    model,
    model_config,
    training_config,
    metadata,
    epoch,
    val_loss,
    reference_observations,
):
    """
    保存行为克隆模型，并记录一批参考预测以便加载后核对。

    输入：
        保存路径 path、模型、模型与训练配置字典、数据处理信息 metadata、轮次和验证损失。
        reference_observations 为归一化观察张量 (样本数, 状态维度)。

    输出：将权重、配置、统计量、参考观察及对应的预测动作写入模型文件，无返回值。
    """
    tensor_metadata = {}
    # 将 metadata 中的 numpy 数组转换为 PyTorch 张量，并移动到 CPU 上
    for name, value in metadata.items():
        tensor_metadata[name] = torch.as_tensor(value).cpu()

    model.eval() # 设置模型为评估模式，确保在保存时不会有训练相关的行为
    with torch.no_grad():
        # reference_observations 是一个批次的状态数据，用于检查模型在特定输入上的预测结果
        reference_predictions = model(reference_observations)

    checkpoint = {
        "model_state_dict": model.state_dict(),     # 模型学到的权重和偏置
        # state_dict() 可以理解为“参数名称与参数数值对应的字典”。
        # 用它保存、再通过 load_state_dict() 恢复，是 PyTorch 官方推荐的模型保存方式。
        "model_config": model_config,
        "training_config": training_config,
        "metadata": tensor_metadata,
        "epoch": epoch,
        "val_loss": val_loss,
        # 用于检查模型在特定输入上的预测结果，便于验证模型是否正确加载和推理
        "reference_observations": reference_observations.detach().cpu(),
        "reference_predictions": reference_predictions.detach().cpu(),
    }

    torch.save(checkpoint, path)


def main():
    """无需传参。按内置配置训练单步行为克隆策略，保存最佳权重、损失日志和学习曲线，并核对加载后的预测。"""
    # 本次实验的配置
    training_config = {
        "seed": 42,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "epochs": 50,
        "train_ratio": 0.8,
        "split_seed": 42,
    }
    model_config = {
        "action_dim": 2,
        "hidden_dim": 128,
    }
    # 设置随机种子，确保实验可复现
    torch.manual_seed(training_config["seed"])
    # 创建输出目录，保存训练结果和模型
    run_dir = create_run("bc_raw")
    checkpoint_path = run_dir / "best_model.pt"
    log_path = run_dir / "history.csv"

    # 复用现有的数据准备函数
    train_loader, val_loader, metadata = prepare_bc_data(
        DATA_DIR,
        batch_size=training_config["batch_size"],
        train_ratio=training_config["train_ratio"],
        split_seed=training_config["split_seed"],
    )
    model_config["obs_dim"] = len(metadata["x_mean"])
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 为本次实验创建模型、损失函数和优化器
    model = BCPolicy(
        obs_dim=model_config["obs_dim"],
        action_dim=model_config["action_dim"],
        hidden_dim=model_config["hidden_dim"],
    ).to(device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    print("========== 实验配置 ==========")
    print("计算设备：", device)
    print("训练样本数：", len(train_loader.dataset))
    print("验证样本数：", len(val_loader.dataset))
    print("每轮训练批次数：", len(train_loader))
    print("训练轮数：", training_config["epochs"])
    print("结果目录：", run_dir)
    print("模型输入维度：", model_config["obs_dim"])
    # 留下少量固定输入，用于保存和加载检查
    reference_batch = next(iter(val_loader))# 获取验证集的第一个批次
    reference_observations = reference_batch["obs"][:8].to(device)

    # 训练前的验证损失
    initial_val_loss = evaluate(
        model,
        val_loader,
        loss_function,
        device,
    )
    if not math.isfinite(initial_val_loss):
        raise RuntimeError("初始验证损失不是有限数值")
    best_val_loss = initial_val_loss
    best_epoch = 0
    save_checkpoint(
        checkpoint_path,
        model,
        model_config,
        training_config,
        metadata,
        best_epoch,
        best_val_loss,
        reference_observations,
    )
    print(f"训练前验证损失：{initial_val_loss:.6f}")
    # 反复遍历训练集，每轮结束后验证
    history = []
    # 保存训练历史到 CSV 文件
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=["epoch", "train_loss", "val_loss"],
        )
        writer.writeheader()
        # 训练循环
        for epoch in range(1, training_config["epochs"] + 1):
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                loss_function,
                device,
            )
            val_loss = evaluate(
                model,
                val_loader,
                loss_function,
                device,
            )
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise RuntimeError("损失出现 NaN 或无穷大")
            # 记录这一轮的结果
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
            history.append(row)
            writer.writerow(row)
            log_file.flush() # 确保每轮训练结果立即写入文件，避免数据丢失
            # 只有验证损失改善时，才更新最佳模型
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path,
                    model,
                    model_config,
                    training_config,
                    metadata,
                    epoch,
                    val_loss,
                    reference_observations,
                )
            message = (
                f"Epoch {epoch:03d} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f}"
            )
            if improved:
                message += " | 已保存新的最佳模型"
            print(message)

    # 复用绘图函数
    figure_path = plot_learning_curves(history, run_dir)
    # 加载保存的最佳模型
    restored_model, _, checkpoint = load_policy(
        checkpoint_path,
        device,
    )
    # 检查恢复后的预测是否与保存时一致
    with torch.no_grad():
        restored_predictions = restored_model(
            checkpoint["reference_observations"]
        )
    torch.testing.assert_close(
        restored_predictions,
        checkpoint["reference_predictions"],
        rtol=1e-5,
        atol=1e-6,
    )

    print("\n========== 训练结束 ==========")
    print("最佳模型所在轮次：", best_epoch)
    print(f"训练前验证损失：{initial_val_loss:.6f}")
    print(f"最佳验证损失：{best_val_loss:.6f}")
    print("保存与加载后的预测一致性检查通过。")
    print("最佳模型：", checkpoint_path)
    print("训练日志：", log_path)
    print("学习曲线：", figure_path)


if __name__ == "__main__":
    main()
