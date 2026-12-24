"""管理训练和评估的结果目录。"""

from itertools import count
from pathlib import Path

# 当前文件在 pusht 目录下，向上两级就是项目根目录。
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUTS = PROJECT_DIR / "outputs"


def find_run(name):
    """输入 outputs 下的实验目录名，返回已确认包含 best_model.pt 的目录路径 Path。"""
    run_dir = OUTPUTS / name
    if not (run_dir / "best_model.pt").is_file():
        raise FileNotFoundError(f"在 {run_dir} 中找不到 best_model.pt")
    return run_dir


def create_run(label):
    """输入实验标签 label，在 outputs 下创建自动编号的训练目录，返回目录路径 Path。"""
    OUTPUTS.mkdir(exist_ok=True)

    # 1. 找出已有实验的最大编号
    last_number = 0
    for folder in OUTPUTS.iterdir():
        prefix = folder.name.partition("_")[0]
        if prefix.isdigit() and folder.is_dir():
            last_number = max(last_number, int(prefix))

    # 2. 从下一个编号开始，重名时继续递增
    for number in count(last_number + 1):
        run_dir = OUTPUTS / f"{number:02d}_{label}"
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            continue


def create_eval(run_dir, name):
    """
    输入训练目录路径 run_dir 和评估名称 name，创建并返回评估目录路径 Path。

    名称已存在时依次追加 _02、_03 等后缀，保留之前的评估结果。
    """
    for index in count(1):
        folder = name if index == 1 else f"{name}_{index:02d}"
        eval_dir = run_dir / folder
        try:
            eval_dir.mkdir()
            return eval_dir
        except FileExistsError:
            continue
