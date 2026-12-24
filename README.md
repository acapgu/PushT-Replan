<<<<<<< HEAD
# Push-T · 生成式推送策略与风险感知重规划

在 Push-T 仿真中，圆形推动器需要把 T 形物块推到指定的位置和角度。物块接近目标时，一次多余的推动就可能破坏已经完成的对齐。**如果策略一次预测整段动作，什么时候值得提前放弃剩余动作，重新规划？**

本项目用 PyTorch 实现行为克隆、扩散策略（Diffusion Policy）和流匹配（Flow Matching），提供从示范处理、模型训练到闭环评估的完整代码。仓库不包含示范数据、模型权重或实验记录。

## 实验设计

| 问题 | 方法 | 代码入口 |
| --- | --- | --- |
| 动作标签的质量如何影响执行？ | 按轨迹划分数据，只对训练标签施加时间错位或坐标抖动 | [示范质量对照](study_quality.py) |
| 如何生成一段动作？ | 时序 U-Net 根据两帧关键点观测预测 16 步目标坐标，默认每次执行其中 8 步 | [模型](pusht/models/) · [推理](pusht/evaluation/inference.py) |
| 接近目标后，哪些动作容易造成回落？ | 从保存的轨迹统计接触、位移、动作段位置和覆盖率变化 | [退化分析](pusht/analysis/diagnose_degradation.py) · [接触分析](pusht/analysis/contact_risk.py) |
| 如果当时改变动作会怎样？ | 在仿真中重放同一段历史，再从相同起点比较不同决策 | [分支复评](pusht/analysis/intervention_window.py) |
| 局部改动对整局有用吗？ | 在相同模型和场景下，比较原计划、风险触发重规划、随机触发与几何精调 | [控制规则](pusht/analysis/risk_control.py) · [闭环评估](pusht/analysis/closed_loop.py) |

覆盖率为物块与目标区域的交集面积占目标面积的比例。除任务成功率外，评估还记录最终覆盖率、峰值与终点的差值、干预频率和决策耗时。

## 快速开始

在项目根目录使用 Python 3.12。建议在独立虚拟环境中按设备选择 [PyTorch 安装方式](https://pytorch.org/get-started/locally/)，然后安装依赖。以下单元测试无需数据集和预训练权重。

```bash
python -m pip install -r requirements.txt
python -m unittest tests.test_policy tests.test_risk_control
```

### 训练与评估

下载 [Push-T 示范数据](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)，解压到项目根目录下的 `data/`，确保其中只有一个 `pusht_cchi_v7_replay.zarr` 目录。数据加载代码在 [pusht/data/](pusht/data/)。

```bash
python train_unet.py --method flow --epochs 18 --ema-decay 0.995
python evaluate_policy.py --run 01_flow_unet_ema --checkpoint last --weights ema --sampler flow --inference-steps 10 --episodes 10 --no-gif
```

训练结果保存在 `outputs/`。示例假设这是第一次训练，请将 `01_flow_unet_ema` 换成实际打印的训练目录名。训练扩散策略可使用 `--method diffusion`，评估时可选 `--sampler ddpm` 或 `--sampler ddim`。

### 比较重规划策略

使用上一步训练的流匹配模型。该入口会检查末轮为第 18 轮、启用 EMA 权重且训练标签未经扰动。先用单场景检查流程，再按需运行对照。

```bash
python -m pusht.analysis.closed_loop --runs 01_flow_unet_ema --quick
python -m pusht.analysis.closed_loop --runs 01_flow_unet_ema --random-control
python -m pusht.analysis.closed_loop --runs 01_flow_unet_ema --geometry
```

风险判断只使用决策时已有的接触、位移和覆盖率历史。离线分支分析可利用后续结果估计候选动作的潜在收益。几何精调额外使用物块形状、目标位姿和控制器参数，作为任务专用对照单独评估。

### 分析示范质量

下面的实验会另外训练原标签、时间错位和坐标抖动三组模型。完成后，使用实验目录中的对照表和轨迹分析回落。若输出目录带编号，请同步修改 `--study`。

```bash
python study_quality.py --method flow --epochs 18 --shifts 1 --noise 8
python -m pusht.analysis.diagnose_degradation --study outputs/quality_study
python -m pusht.analysis.contact_risk --study outputs/quality_study
```

## 参考

- [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) · 策略方法与示范数据
- [Gym-PushT](https://pypi.org/project/gym-pusht/) · 二维推送仿真环境
=======
# PushT-Replan
Generative robot manipulation on Push-T with Diffusion Policy, Flow Matching, demonstration quality analysis, and risk-aware replanning.
>>>>>>> 42b6fef57607577fef5f3f170ff18fca54196921
