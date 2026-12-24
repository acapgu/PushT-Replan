import csv
import math
from importlib.metadata import version

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
import numpy as np

from pusht.data.data_pipeline import prepare_mlp_data
from pusht.models.diffusion import make_scheduler, prepare_noise_batch
from pusht.training.engine import train_one_epoch, evaluate
from pusht.models.flow_matching import prepare_flow_batch
from pusht.models.model import NoisePredictor
from pusht.experiments import DATA_DIR, create_run

def main():
    """无需传参。按内置配置读取 5 维状态序列并训练扩散 MLP，在实验目录保存训练日志和最佳权重。"""
    cfg = {
        "seed": 42,
        "batch_size": 64,
        "lr": 1e-3,
        "epochs": 50,
        "train_ratio": 0.8,
        "split_seed": 42,
        "obs_horizon": 4,
        "act_horizon": 4,
        "num_steps": 100,
        "hidden_dim": 128,
        "val_seed": 12345,
    }
    torch.manual_seed(cfg["seed"])
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    run_dir = create_run(f"diffusion_mlp_obs{cfg['obs_horizon']}")
    # 准备正式训练数据
    train_loader, val_loader, data_meta = prepare_mlp_data(
        data_dir=DATA_DIR,
        batch_size=cfg["batch_size"],
        train_ratio=cfg["train_ratio"],
        split_seed=cfg["split_seed"],
        obs_steps=cfg["obs_horizon"],
        pred_steps=cfg["act_horizon"],
    )
    # 根据实际样本形状创建网络
    sample = train_loader.dataset[0]
    model_cfg = {
        "obs_dim": sample["obs"].shape[-1],
        "act_dim": sample["action"].shape[-1],
        "obs_horizon": sample["obs"].shape[0],
        "act_horizon": sample["action"].shape[0],
        "num_steps": cfg["num_steps"],
        "hidden_dim": cfg["hidden_dim"],
    }

    noise_net = NoisePredictor(**model_cfg).to(device)
    # 调用公共训练函数
    fit_diffusion(
        noise_net, model_cfg, cfg, device,
        train_loader, val_loader, data_meta,
        run_dir, policy_type="diffusion_mlp",
    )


def fit_diffusion(
    noise_net, model_cfg, cfg, device,
    train_loader, val_loader, data_meta,
    run_dir, policy_type,
):
    """
    训练扩散或流匹配策略，分别用噪声或速度预测损失选择权重。

    输入：
        noise_net 为噪声或速度预测网络，model_cfg 和 cfg 分别为网络与训练配置字典。
        train_loader 和 val_loader 提供观察与动作批次，data_meta 保存数据处理信息。
        device 指定计算设备，run_dir 为实验目录，policy_type 标记策略类型。

    输出：保存逐轮损失、最佳模型和最后一轮权重。启用 EMA 时同时保存同轮原始权重。
    """
    best_path = run_dir / "best_model.pt"
    is_flow = policy_type == "flow_unet"
    scheduler = None if is_flow else make_scheduler(num_steps=cfg["num_steps"])
    ema_model = None
    decay = cfg.get("ema_decay", 0.0)
    if not 0 <= decay < 1:
        raise ValueError("EMA 衰减系数应在 [0, 1) 内，0 表示关闭")
    if decay:
        # 第一次复制更新后的网络，此后按 decay 平滑。优化器只更新原网络。
        ema_model = AveragedModel(noise_net, multi_avg_fn=get_ema_multi_avg_fn(decay))
    loss_fn = nn.MSELoss()
    # 优化器创建一次，后续各轮复用
    optimizer = torch.optim.Adam(
        noise_net.parameters(),
        lr=cfg["lr"],
    )
    # 指定训练和验证怎样整理一批数据
    val_rng = torch.Generator(device=device)

    def train_batch_fn(obsseq, actseq, generator=None):
        """将观察和专家动作张量转为网络输入元组和目标张量，目标由训练方法决定。"""
        if is_flow:
            return prepare_flow_batch(obsseq, actseq, generator=generator)
        return prepare_noise_batch(obsseq, actseq, scheduler, generator=generator)

    def val_batch_fn(obsseq, actseq):
        """用验证专用随机数生成器整理观察和动作，返回模型输入和监督目标。"""
        return train_batch_fn(obsseq, actseq, generator=val_rng)

    def validate(model):
        """对给定模型使用相同的验证样本、随机噪声和时间，返回平均预测损失。"""
        val_rng.manual_seed(cfg["val_seed"])
        # DataLoader 迭代器会消耗 CPU 随机数。额外验证 EMA 时不改变下轮训练顺序。
        with torch.random.fork_rng(devices=[]):
            return evaluate(model, val_loader, loss_fn, device, batch_fn=val_batch_fn)

    # 准备以后推理需要的统计量与划分信息
    tensor_meta = {}
    for key, value in data_meta.items():
        if isinstance(value, np.ndarray):
            tensor_meta[key] = torch.as_tensor(value)
        else:
            tensor_meta[key] = value

    initial_val = validate(noise_net)
    if not math.isfinite(initial_val):
        raise RuntimeError("初始验证损失不是有限数值")

    # 保存参数、配置和统计量，供下一阶段采样使用
    def save_checkpoint(path, epoch, raw_loss, ema_loss):
        """把同轮原始权重、可选的 EMA 权重及各自的验证损失写入指定路径。"""
        torch.save(
            {
                "policy_type": policy_type,
                "model_state_dict": noise_net.state_dict(),
                "ema_state_dict": ema_model.module.state_dict() if ema_model is not None else None,
                "selection_weights": "ema" if ema_model is not None else "raw",
                "model_config": model_cfg,
                "training_config": cfg,
                "scheduler_config": None if is_flow else dict(scheduler.config),
                "metadata": tensor_meta,
                "epoch": epoch,
                "val_loss": raw_loss,
                "ema_val_loss": ema_loss,
                "initial_val_loss": initial_val,
                "torch_version": str(torch.__version__),
                "diffusers_version": version("diffusers"),
            },
            path,
        )

    best_val = initial_val
    best_epoch = 0
    save_checkpoint(best_path, 0, initial_val, initial_val if ema_model is not None else None)
    print("计算设备：", device)
    print("结果目录：", run_dir)
    print(f"训练前验证损失：{initial_val:.6f}")
    # 完整训练：每轮训练后验证，改善时保存
    with (run_dir / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "ema_val_loss"])
        for epoch in range(1, cfg["epochs"] + 1):
            train_loss = train_one_epoch(
                noise_net,
                train_loader,
                optimizer,
                loss_fn,
                device,
                batch_fn=train_batch_fn,
                ema_model=ema_model,
            )
            raw_loss = validate(noise_net)
            ema_loss = validate(ema_model) if ema_model is not None else None
            val_loss = ema_loss if ema_loss is not None else raw_loss
            if (
                not math.isfinite(train_loss)
                or not math.isfinite(raw_loss)
                or not math.isfinite(val_loss)
            ):
                raise RuntimeError("训练或验证损失出现异常")
            writer.writerow([epoch, train_loss, raw_loss, ema_loss])
            log_file.flush()

            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                best_epoch = epoch
                save_checkpoint(best_path, epoch, raw_loss, ema_loss)
            # 数据质量实验使用固定轮次，避免各组最佳轮次不同。
            if epoch == cfg.get("save_epoch"):
                save_checkpoint(run_dir / f"epoch{epoch}_model.pt", epoch, raw_loss, ema_loss)
            if epoch == cfg["epochs"]:
                save_checkpoint(run_dir / "last_model.pt", epoch, raw_loss, ema_loss)
            ema_text = f" | ema={ema_loss:.6f}" if ema_loss is not None else ""
            marker = " | 已保存最佳模型" if improved else ""
            print(
                f"Epoch {epoch:03d} | "
                f"train={train_loss:.6f} | "
                f"val={raw_loss:.6f}{ema_text}{marker}", flush=True,
            )
    print("最佳轮次：", best_epoch)
    print(f"最佳验证损失：{best_val:.6f}")
    print("最佳模型：", best_path)


if __name__ == "__main__":
    main()
