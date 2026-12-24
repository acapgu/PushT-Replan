"""用 A 和 C 组的实际轨迹生成可离线播放的单文件网页。"""

import argparse
import json
from pathlib import Path

import numpy as np


def read_case(folder, training_seed, seed):
    """
    输入评估目录、训练种子和场景种子，返回一对回放数据。
    只导出绘图用的位姿、覆盖率和干预时刻，省略权重、路径和动作指令。
    """
    result = {"train": training_seed, "scene": seed}
    for method in ["A", "C"]:
        path = folder / f"{training_seed}_{seed}_{method}.npz"
        with np.load(path) as data:
            states = data["states"]
            coverage = data["coverages"]
            if states.shape != (len(coverage) + 1, 5) or not len(coverage):
                raise ValueError(f"{path.name} 缺少初始状态或逐步记录")
            if method == "C":
                # 轨迹下标从 0 开始，页面显示执行后的步号，从 1 开始。
                events = np.flatnonzero(data["triggered"]) + 1
                result["events"] = events.tolist()
                if len(events):
                    index = events[0] - 1
                    movement = states[index, :2] - states[index - 1, :2]
                    result["speed"] = round(float(np.linalg.norm(movement)), 2)
            # 第 0 帧只展示初始位置。环境尚未执行动作，没有保存初始覆盖率。
            result[method] = {
                "poses": states.astype(float).round(5).tolist(),
                "scores": [None] + coverage.astype(float).tolist(),
            }

    # 两条轨迹只在首次干预之前共用历史。之后由各自的控制器独立执行。
    shared = min(len(result["A"]["poses"]), len(result["C"]["poses"]))
    if result["events"]:
        shared = result["events"][0]
    first = result["A"]["poses"][:shared]
    second = result["C"]["poses"][:shared]
    if len(first) != len(second) or not np.allclose(first, second, atol=1e-4, rtol=0):
        raise ValueError("首次干预前状态不同，请核对模型和场景")
    return result


def export_replay(folder, cases):
    """输入闭环目录和种子对列表，返回新建网页路径。省略种子时优先展示首个有干预的场景。"""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if not {"A", "C"}.issubset(config["methods"]):
        raise ValueError("需要包含 A、C 两组的闭环记录")
    records = []
    if cases:
        for training_seed, seed in cases:
            records.append(read_case(folder, training_seed, seed))
    else:
        for path in sorted(folder.glob("*_C.npz")):
            train, scene, _ = path.stem.split("_")
            record = read_case(folder, int(train), int(scene))
            if not records or record["events"]:
                records = [record]
            if record["events"]:
                break
    if not records:
        raise ValueError("目录中没有配对轨迹")

    payload = {
        "cases": records,
        "minimum": float(config["min_coverage"]),
        "limit": float(config["speed_limit"]),
        "previous": float(config["previous_drop_limit"]),
    }
    template = Path(__file__).with_name("replay_template.html")
    page = template.read_text(encoding="utf-8")
    content = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    page = page.replace("__PUSHT_PAYLOAD__", content)
    output = folder / "replay.html"
    number = 1
    while output.exists():
        number += 1
        output = folder / f"replay_{number:02d}.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将两组闭环记录导出为本地交互回放")
    parser.add_argument("folder", type=Path, help="含 A 和 C 的评估目录")
    parser.add_argument("--case", action="append", type=int, nargs=2,
                        metavar=("TRAIN", "SCENE"), help="指定训练种子和场景编号，可重复")
    args = parser.parse_args()
    print("回放文件", export_replay(args.folder, args.case))
