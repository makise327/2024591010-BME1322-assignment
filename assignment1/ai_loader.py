#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ai_loader.py —— 按统一对战协议加载任意 AI 文件（CLI / GUI / 实验脚本共用）。"""

from __future__ import annotations

import importlib.util
import itertools
import sys
import time
from pathlib import Path

_seq = itertools.count(1)


def load_ai(path):
    """从文件加载 GomokuAI 类与显示名 NAME，返回 (cls, name)。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"AI 文件不存在: {path}")
    module_name = f"_gomoku_ai_{next(_seq)}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "GomokuAI"):
        raise AttributeError(f"{path} 中没有找到 GomokuAI 类")
    name = getattr(module, "NAME", None) or path.stem
    return module.GomokuAI, str(name), module


class AIPlayer:
    """包装一个 AI 实例，负责计时、合法性校验与异常兜底。"""

    def __init__(self, cls, name, player_id, board_size, win_length, time_limit):
        self.name = name
        self.player_id = player_id
        self.time_limit = time_limit
        try:
            self.ai = cls(player_id, board_size, win_length)
        except Exception as exc:                       # 构造失败 => 按协议判负
            self.ai = None
            self.error = f"构造函数异常: {exc!r}"
        else:
            self.error = None

    def move(self, board, last_opponent_move):
        """调用 AI，返回 (move, elapsed, error)。"""
        if self.ai is None:
            return None, 0.0, self.error
        start = time.perf_counter()
        try:
            move = self.ai.get_move([row[:] for row in board],
                                    last_opponent_move, self.time_limit)
        except Exception as exc:
            return None, time.perf_counter() - start, f"异常: {exc!r}"
        elapsed = time.perf_counter() - start
        if elapsed > self.time_limit:
            return move, elapsed, f"超时 ({elapsed:.2f}s > {self.time_limit:.2f}s)"
        if (not isinstance(move, (tuple, list)) or len(move) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in move)):
            return None, elapsed, f"非法返回值: {move!r}"
        return (int(move[0]), int(move[1])), elapsed, None
