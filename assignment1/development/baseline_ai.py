"""历史基准与对比实验 AI 模型 (Baseline AI Models)

提供作业迭代过程中的各个基线对比版本：
- BaselineAI (B0): 纯 Alpha-Beta 剪枝与启发式评估（无置换表，无战术延伸）
- TTBaselineAI (B1): 引入置换表（Transposition Table）的 Alpha-Beta 模型
- ThreatExtensionBaselineAI (B2): 引入置换表与战术延伸（Threat Extension）的博弈模型
- PNBaselineAI (B3): 引入早期分层邻域（Progressive Neighborhood）的对比模型
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gomoku_ai import GomokuAI


class BaselineAI(GomokuAI):
    """纯 Alpha-Beta 搜索基准版本 (B0)"""
    def __init__(self, player_id: int, board_size: int, win_length: int):
        super().__init__(player_id, board_size, win_length)
        self.configure("B0")


class TTBaselineAI(GomokuAI):
    """加入置换表缓存的 Alpha-Beta 基线版本 (B1)"""
    def __init__(self, player_id: int, board_size: int, win_length: int):
        super().__init__(player_id, board_size, win_length)
        self.configure("B1")


class ThreatExtensionBaselineAI(GomokuAI):
    """加入置换表与战术延伸的基线版本 (B2)"""
    def __init__(self, player_id: int, board_size: int, win_length: int):
        super().__init__(player_id, board_size, win_length)
        self.configure("B2")


class PNBaselineAI(GomokuAI):
    """分层邻域对比实验版本 (B3)"""
    def __init__(self, player_id: int, board_size: int, win_length: int):
        super().__init__(player_id, board_size, win_length)
        self.configure("B3")
