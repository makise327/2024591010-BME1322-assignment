# -*- coding: utf-8 -*-
"""random_ai.py -- 课程提供的参考实现：随机合法落子（保持原样以便自测）。

来源：BME1322 Assignment 1 讲义附带的参考 AI。
作为实力基线与协议自测对手使用。
"""

import random


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length

    def get_move(self, board, last_opponent_move, time_limit):
        empties = [(r, c) for r in range(self.board_size)
                   for c in range(self.board_size) if board[r][c] == 0]
        return random.choice(empties)
