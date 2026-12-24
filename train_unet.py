import argparse
from pathlib import Path

import torch

from pusht.data.data_pipeline import prepare_keypoint_data
from pusht.experiments import DATA_DIR, create_run
from pusht.training.train_diffusion import fit_diffusion
from pusht.models.unet import CondUnet1d


def main(
    method="diffusion", epochs=50, seed=42, ema_decay=0.0,
    action_noise_std=0.0, action_shift=0, quality_seed=2026, save_epoch=None,
):
    """
    使用同一个条件一维 U-Net 训练扩散策略或流匹配策略。

    输入：训练方法、轮数、训练种子、EMA 衰减和动作标签扰动参数。
        save_epoch 可指定额外保存的中间轮次，便于在同一次训练中比较训练时长。
    输出：新实验目录的 Path，包含逐轮损失、最佳和最后一轮权重及可选中间权重。
    """
    if method not in ("diffusion", "flow") or epochs < 1 or not 0 <= ema_decay < 1:
        raise ValueError("请检查训练方法、轮次和 EMA 衰减系数")
    if save_epoch is not None and not 0 < save_epoch < epochs:
        raise ValueError("中间存档轮次应大于 0 且小于总轮次")
    cfg = {
        "seed": seed,
        "batch_size": 64,
        "lr": 1e-4,
        "epochs": epochs,
        "train_ratio": 0.8,
        "split_seed": 42,
        "num_steps": 100 if method == "diffusion" else None,
        "embed_dim": 64,
        "val_seed": 12345,
        "ema_decay": ema_decay,
        "action_noise_std": action_noise_std,
        "action_shift": action_shift,
        "quality_seed": quality_seed,
        "save_epoch": save_epoch,
    }

    # 1. 设置随机种子和计算设备
    torch.manual_seed(cfg["seed"])
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 2. 准备关键点观察数据
    train_loader, val_loader, data_meta = prepare_keypoint_data(
        data_dir=DATA_DIR,
        batch_size=cfg["batch_size"],
        train_ratio=cfg["train_ratio"],
        split_seed=cfg["split_seed"],
        action_noise_std=action_noise_std,
        action_shift=action_shift,
        quality_seed=quality_seed,
    )

    # 3. 根据实际数据形状确定模型配置
    sample = train_loader.dataset[0]
    model_cfg = {
        "obs_dim": sample["obs"].shape[-1],
        "act_dim": sample["action"].shape[-1],
        "obs_horizon": sample["obs"].shape[0],
        "act_horizon": sample["action"].shape[0],
        "embed_dim": cfg["embed_dim"],
    }
    # 4. 创建条件一维 U-Net
    noise_net = CondUnet1d(**model_cfg).to(device)
    # 5. 创建实验目录
    policy_type = f"{method}_unet"
    label = policy_type
    if ema_decay:
        label += "_ema"
    if action_noise_std:
        label += f"_noise{action_noise_std:g}"
    if action_shift:
        label += f"_shift{action_shift}"
    run_dir = create_run(label)
    # 6. 调用公共训练函数
    fit_diffusion(
        noise_net, model_cfg, cfg, device,
        train_loader, val_loader, data_meta,
        run_dir, policy_type=policy_type,
    )
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练关键点策略，默认保留原扩散配置")
    parser.add_argument("--method", choices=["diffusion", "flow"], default="diffusion")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--save-epoch", type=int, help="额外保存这一轮权重，不中断训练")
    parser.add_argument("--seed", type=int, default=42, help="训练种子，不改变示范划分")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="0 关闭 EMA")
    parser.add_argument("--quality-seed", type=int, default=2026, help="训练标签扰动种子")
    quality = parser.add_mutually_exclusive_group()
    quality.add_argument("--action-noise-std", type=float, default=0.0, help="目标坐标噪声标准差，像素")
    quality.add_argument("--action-shift", type=int, default=0, help="动作标签错位帧数，正数取未来动作")
    main(**vars(parser.parse_args()))
