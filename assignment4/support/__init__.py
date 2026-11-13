"""BME1322 Assignment 4 辅助模块。

本包只承载公共函数、绘图规范、数据探索、基线核对与扩展分析；
Task A 分类与 Task B 回归的主实验逻辑保留在 ``assignment4/`` 下的
``classify.py``、``regress.py``、``ablations.py`` 与 ``main.py``。

``ASSIGNMENT_DIR`` 指向 ``assignment4/``，正式图表统一写在该目录下的
``figures/``，避免因模块搬进 ``support/`` 而把图输出到错误位置。
"""

from pathlib import Path

# support/ -> assignment4/
ASSIGNMENT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ASSIGNMENT_DIR / "figures"

__all__ = ["ASSIGNMENT_DIR", "FIG_DIR"]
