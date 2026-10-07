#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gomoku_game.py —— 广义五子棋棋局逻辑（与界面无关，可被 CLI / GUI 复用）

规则（与作业讲义一致）
----------------------
* 棋盘为 N x N 方格，N 与连珠数 K 由外部配置（默认 15 x 15、K = 5）。
* 0 = 空位，1 = 黑棋（先手），2 = 白棋；坐标 (row, col) 从 0 开始。
* 任意一方在横、竖、两条斜线任一方向上连成 K 子**及以上**即获胜
  （长连同样判胜，无禁手）。
* 棋盘下满仍无人成 K 连，判和棋。
"""

from __future__ import annotations

EMPTY, BLACK, WHITE = 0, 1, 2
STONE_CHAR = {EMPTY: ".", BLACK: "X", WHITE: "O"}
PLAYER_NAME = {BLACK: "黑棋(X)", WHITE: "白棋(O)"}
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def other_player(player):
    return WHITE if player == BLACK else BLACK


def validate_config(board_size, win_length):
    """校验 (N, K) 组合，非法时抛出 ValueError。"""
    if board_size < 3:
        raise ValueError(f"棋盘边长 N 必须 >= 3，当前为 {board_size}")
    if not (3 <= win_length <= board_size):
        raise ValueError(f"必须满足 3 <= K <= N，当前 N={board_size}, K={win_length}")


def check_win(grid, row, col, player, win_length):
    """判断 (row, col) 处的 player 棋子是否构成 K 连（含长连）。"""
    n = len(grid)
    for dr, dc in DIRECTIONS:
        count = 1
        for sign in (1, -1):
            rr, cc = row + sign * dr, col + sign * dc
            while 0 <= rr < n and 0 <= cc < n and grid[rr][cc] == player:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= win_length:
            return True
    return False


def format_board(grid):
    """返回便于终端阅读的棋盘文本。"""
    n = len(grid)
    header = "    " + " ".join(f"{c:>2}" for c in range(n))
    lines = [header]
    for r in range(n):
        lines.append(f"{r:>3} " + " ".join(f"{STONE_CHAR[v]:>2}" for v in grid[r]))
    return "\n".join(lines)


class Board:
    """棋局状态：落子、悔棋、胜负与和棋判定。"""

    def __init__(self, board_size=15, win_length=5):
        validate_config(board_size, win_length)
        self.board_size = board_size
        self.win_length = win_length
        self.reset()

    # ------------------------------------------------------------ 基础操作

    def reset(self):
        n = self.board_size
        self.grid = [[EMPTY] * n for _ in range(n)]
        self.moves = []                 # [(row, col, player), ...]
        self.current = BLACK            # 黑先
        self._winner = 0
        self._win_line = None
        return self

    @property
    def last_move(self):
        if not self.moves:
            return None
        r, c, _ = self.moves[-1]
        return (r, c)

    @property
    def move_count(self):
        return len(self.moves)

    def in_bounds(self, row, col):
        return 0 <= row < self.board_size and 0 <= col < self.board_size

    def is_legal(self, row, col):
        return (self._winner == 0 and self.in_bounds(row, col)
                and self.grid[row][col] == EMPTY)

    def place(self, row, col, player=None):
        """落子。合法则返回 True，并切换手方；否则返回 False。"""
        if player is None:
            player = self.current
        if not self.is_legal(row, col):
            return False
        if player not in (BLACK, WHITE):
            return False
        self.grid[row][col] = player
        self.moves.append((row, col, player))
        if check_win(self.grid, row, col, player, self.win_length):
            self._winner = player
            self._win_line = self._find_win_line(row, col, player)
        else:
            self.current = other_player(player)
        return True

    def undo(self):
        """悔棋一手，返回是否成功。"""
        if not self.moves:
            return False
        row, col, player = self.moves.pop()
        self.grid[row][col] = EMPTY
        self._winner = 0
        self._win_line = None
        self.current = player
        return True

    # ------------------------------------------------------------ 胜负判定

    def _find_win_line(self, row, col, player):
        """返回获胜的 K 连坐标列表（用于界面高亮），找不到则 None。"""
        k = self.win_length
        for dr, dc in DIRECTIONS:
            cells = [(row, col)]
            for sign in (1, -1):
                rr, cc = row + sign * dr, col + sign * dc
                while (self.in_bounds(rr, cc)
                       and self.grid[rr][cc] == player):
                    if sign == 1:
                        cells.append((rr, cc))
                    else:
                        cells.insert(0, (rr, cc))
                    rr += sign * dr
                    cc += sign * dc
            if len(cells) >= k:
                return cells
        return None

    @property
    def winner(self):
        return self._winner

    @property
    def win_line(self):
        return self._win_line

    def is_full(self):
        return len(self.moves) == self.board_size * self.board_size

    def is_over(self):
        return self._winner != 0 or self.is_full()

    def result(self):
        """返回 (winner, reason)：winner 为 0 表示未结束或和棋。"""
        if self._winner:
            return self._winner, f"{self.win_length}-in-a-row"
        if self.is_full():
            return 0, "draw"
        return 0, "playing"

    def legal_moves(self):
        n = self.board_size
        return [(r, c) for r in range(n) for c in range(n)
                if self.grid[r][c] == EMPTY]

    # ------------------------------------------------------------ 杂项

    def copy(self):
        new = Board.__new__(Board)
        new.board_size = self.board_size
        new.win_length = self.win_length
        new.grid = [row[:] for row in self.grid]
        new.moves = list(self.moves)
        new.current = self.current
        new._winner = self._winner
        new._win_line = list(self._win_line) if self._win_line else None
        return new

    def __str__(self):
        return format_board(self.grid)
