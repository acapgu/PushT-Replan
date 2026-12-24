import argparse
import csv
import json
from datetime import datetime
from time import perf_counter
from importlib.metadata import version
import numpy as np
import torch

from pusht.experiments import create_eval, find_run
from pusht.evaluation.metrics import aggregate_metrics, episode_metrics
from pusht.evaluation.rollout import make_env, run_episode, keypoint_obs_from_state, state_from_info
from pusht.visualization import save_rollout_gif

from pusht.models.diffusion import make_scheduler
from pusht.evaluation.inference import (
    load_policy,
    predict_action,
    DiffusionController,
)


def checkpoint_label(name):
    """把 best、last 或正整数轮次转成存档名前缀，例如第 12 轮对应 epoch12。"""
    if name in ("best", "last"):
        return name
    if str(name).isdecimal() and int(name) > 0:
        return f"epoch{int(name)}"
    raise ValueError("存档应为 best、last 或已保存的正整数轮次")


def build_policy(model, stats, checkpoint, device, exec_steps, sampler, inference_steps, clip_range):
    """
    根据存档配置创建闭环策略，并核对采样器、权重类型和执行窗口是否匹配。
    返回可调用的策略对象和这次实际使用的推理配置。
    """
    policy_type = stats["policy_type"]
    is_flow = policy_type == "flow_unet"
    is_unet = policy_type in ("diffusion_unet", "flow_unet")
    if policy_type == "bc_mlp":
        if sampler != "auto" or inference_steps is not None or clip_range is not None or exec_steps not in (None, 1):
            raise ValueError("行为克隆每步直接预测一个动作，不使用生成式采样参数")

        def policy(state):
            """从一帧原始状态 (5,) 预测推动器目标坐标 (2,)。"""
            return predict_action(model, stats, state, device)

        sampler = "direct"
        exec_start, exec_steps, inference_steps = 0, 1, 1
        scheduler = None
    else:
        # 1. 从训练元数据恢复时间对齐方式。执行长度与生成一段动作的计算步数独立。
        metadata = checkpoint["metadata"]
        exec_start = metadata["exec_start"] if is_unet else 0
        if exec_steps is None:
            exec_steps = metadata["exec_steps"] if is_unet else 4
        if sampler == "auto":
            sampler = "flow" if is_flow else "ddpm"
        if is_flow:
            if sampler != "flow" or clip_range is not None:
                raise ValueError("流匹配权重只支持 flow 采样，不使用扩散裁剪")
            scheduler = None
            if inference_steps is None:
                inference_steps = 10
        else:
            if sampler not in ("ddpm", "ddim"):
                raise ValueError("扩散权重只支持 ddpm 或 ddim 采样")
            scheduler = make_scheduler(
                config=checkpoint["scheduler_config"],
                sampler=sampler, clip_range=clip_range,
            )
            if inference_steps is None:
                inference_steps = scheduler.config.num_train_timesteps
            if inference_steps > scheduler.config.num_train_timesteps:
                raise ValueError("推理步数不能超过训练噪声等级数")
        if inference_steps < 1:
            raise ValueError("推理步数必须为正数")

        # 2. 两种生成策略共用观察历史、归一化和动作队列。
        policy = DiffusionController(
            model, stats, scheduler, device,
            exec_steps=exec_steps, exec_start=exec_start,
            obs_fn=keypoint_obs_from_state if is_unet else None,
            inference_steps=inference_steps,
        )

    config = {
        "policy_type": policy_type,
        "weights": stats["weights"],
        "sampler": sampler,
        "inference_steps": inference_steps,
        "obs_horizon": stats["obs_horizon"],
        "act_horizon": checkpoint["model_config"].get("act_horizon", 1),
        "exec_start": exec_start,
        "exec_steps": exec_steps,
        "initial_history": "repeat_initial_state" if sampler != "direct" else None,
        "scheduler_config": dict(scheduler.config) if scheduler is not None else None,
    }
    return policy, config


def timed_episode(env, policy, device, seed, sample_seed, record_frames):
    """
    输入环境、策略、计算设备、场景种子、采样种子和录像开关。
    返回单场景指标、含规划位置和耗时的轨迹，以及可选图像帧。
    """
    if sample_seed is not None:
        policy.reset(seed=sample_seed)
    plan_steps = []
    plan_ms = []
    step = 0

    def timed_action(state):
        """根据当前状态返回单步坐标，仅在需要生成新动作时记录规划延迟。"""
        nonlocal step
        planning = sample_seed is None or not policy.action_queue
        if planning:
            plan_steps.append(step)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
        action = policy(state)
        if planning:
            # GPU 异步执行，等本次规划完成再计时。仿真、渲染和文件读写均不计入。
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            plan_ms.append((perf_counter() - start) * 1000)
        step += 1
        return action

    summary, trajectory, frames = run_episode(env, timed_action, seed, record_frames)
    trajectory["plan_steps"] = np.asarray(plan_steps, dtype=np.int32)
    trajectory["plan_ms"] = np.asarray(plan_ms)
    summary["sample_seed"] = sample_seed
    summary.update(episode_metrics(trajectory, plan_steps, plan_ms))
    return summary, trajectory, frames


def main(
    clip_range=None, exec_steps=None, *, run_name,
    weights="auto", checkpoint_name="best", sampler="auto", inference_steps=None,
    start_seed=1000, episodes=10, sample_start=None, max_steps=300, no_gif=False,
):
    """
    用同一评估流程运行行为克隆、扩散和流匹配策略。

    输入：训练目录、权重、采样参数、连续场景和采样种子范围、每场步数上限。
    输出：新评估目录的 Path，内含配置、逐场景结果、轨迹和整组指标。
    """
    if episodes < 1 or max_steps < 1 or start_seed < 0 or (sample_start is not None and sample_start < 0):
        raise ValueError("场景数和步数必须为正，种子必须非负")
    label = checkpoint_label(checkpoint_name)
    if clip_range is not None and not np.isfinite(clip_range):
        raise ValueError("裁剪范围必须是有限数")
    run_dir = find_run(run_name)
    checkpoint_path = run_dir / f"{label}_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到 {checkpoint_path.name}，请确认训练时保存了该轮次")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stats, checkpoint = load_policy(checkpoint_path, device, weights=weights)
    policy, config = build_policy(
        model, stats, checkpoint, device, exec_steps, sampler, inference_steps, clip_range
    )
    sampler = config["sampler"]
    seeds = list(range(start_seed, start_seed + episodes))
    # 兼容原来的规则。指定 sample_start 后可以固定场景、只更换生成噪声。
    sample_seeds = None
    if sampler != "direct":
        first = start_seed if sample_start is None else sample_start
        sample_seeds = list(range(first, first + episodes))

    eval_name = f"eval_{episodes}_exec{config['exec_steps']}"
    if sampler not in ("direct", "ddpm") or inference_steps is not None:
        eval_name += f"_{sampler}{config['inference_steps']}"
    if label != "best":
        eval_name += f"_{label}"
    if checkpoint.get("ema_state_dict") is not None:
        eval_name += "_" + config["weights"]
    if clip_range is not None:
        eval_name += f"_clip{clip_range:g}"
    output_dir = create_eval(run_dir, eval_name)
    loss_key = "ema_val_loss" if stats["weights"] == "ema" else "val_loss"
    print("结果目录：", output_dir)
    print("策略与权重：", config["policy_type"], stats["weights"], checkpoint["epoch"])
    print("采样器与步数：", sampler, config["inference_steps"], "设备：", device)

    env = make_env(max_steps=max_steps)
    summaries = []
    all_plan_ms = []
    try:
        config.update({
            "checkpoint": str(checkpoint_path),
            "epoch": checkpoint["epoch"],
            "val_loss": checkpoint[loss_key],
            "training_config": checkpoint.get("training_config"),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "parameters": sum(p.numel() for p in model.parameters()),
            "torch_version": str(torch.__version__),
            "gym_pusht_version": version("gym-pusht"),
            "gymnasium_version": version("gymnasium"),
            "pymunk_version": version("pymunk"),
            "diffusers_version": version("diffusers"),
            "seeds": seeds,
            "sample_seeds": sample_seeds,
            "max_steps": max_steps,
            "success_threshold": env.unwrapped.success_threshold,
            "control_hz": env.unwrapped.control_hz,
            "clip_actions": True,
            "state_source": "info.pos_agent + info.block_pose; angle modulo 2*pi",
            "warmup_plans": 2,
        })
        with (output_dir / "evaluation_config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, ensure_ascii=False, indent=2, allow_nan=False)

        # 预热后重新 reset，不消耗正式实验的采样随机数，也不改变场景。
        _, info = env.reset(seed=start_seed)
        for _ in range(config["warmup_plans"]):
            if sample_seeds is not None:
                policy.reset(seed=0)
            policy(state_from_info(info))
        del checkpoint  # 释放同轮备用权重，显存只统计运行中的模型及其推理开销。
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        summary_path = output_dir / "summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as file:
            for index, seed in enumerate(seeds):
                sample_seed = sample_seeds[index] if sample_seeds is not None else None
                summary, trajectory, frames = timed_episode(
                    env, policy, device, seed, sample_seed,
                    record_frames=(index == 0 and not no_gif),
                )
                np.savez(output_dir / f"trajectory_seed_{seed}.npz", **trajectory)
                if frames:
                    save_rollout_gif(
                        frames, output_dir / f"rollout_seed_{seed}.gif",
                        fps=env.metadata["render_fps"],
                    )
                if index == 0:
                    writer = csv.DictWriter(file, fieldnames=list(summary))
                    writer.writeheader()
                writer.writerow(summary)
                file.flush()
                summaries.append(summary)
                all_plan_ms.extend(trajectory["plan_ms"])
                print(
                    f"seed={seed} | success={summary['success']} | steps={summary['steps']} | "
                    f"max={summary['max_coverage']:.3f} | final={summary['final_coverage']:.3f}",
                    flush=True,
                )
    finally:
        env.close()

    metrics = aggregate_metrics(summaries, all_plan_ms)
    metrics["peak_allocated_mib"] = (
        torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
    )
    total = sum(row["steps"] for row in summaries)
    clipped = sum(row["steps"] * row["clipped_fraction"] for row in summaries)
    metrics["clipped_fraction"] = clipped / total
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"成功 {metrics['successes']}/{episodes}，平均最高覆盖率 {metrics['mean_max_coverage']:.2%}，"
          f"平均最终覆盖率 {metrics['mean_final_coverage']:.2%}")
    print(f"单次规划 P50 / P95：{metrics['plan_ms_p50']:.2f} / {metrics['plan_ms_p95']:.2f} ms")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push-T 闭环评估与规划耗时统计")
    parser.add_argument("--run", dest="run_name", required=True, help="outputs 下的训练目录名")
    parser.add_argument("--checkpoint", dest="checkpoint_name", default="best", help="best、last 或已保存的轮次")
    parser.add_argument("--weights", choices=["auto", "raw", "ema"], default="auto")
    parser.add_argument("--sampler", choices=["auto", "ddpm", "ddim", "flow"], default="auto")
    parser.add_argument("--inference-steps", type=int, help="每次重新规划的网络调用次数")
    parser.add_argument("--exec-steps", type=int, help="每次重新规划后连续执行的动作数")
    parser.add_argument("--clip", dest="clip_range", type=float, help="扩散采样的干净动作裁剪范围")
    parser.add_argument("--start-seed", type=int, default=1000, help="首个场景编号")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--sample-start", type=int, help="首个采样种子，默认跟随场景编号")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--no-gif", action="store_true", help="批量实验时跳过渲染")
    main(**vars(parser.parse_args()))
