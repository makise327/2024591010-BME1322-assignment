#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gomoku_ai.py —— BME1322 Assignment 1 广义五子棋 AI（统一对战协议 v1）

算法概要
--------
* **搜索框架**：Negamax + Alpha-Beta 剪枝，配合**迭代加深**（Iterative
  Deepening）。任何一层搜索若无暇完成，就退回上一层已经完整搜索出的结果，
  因此"永远有一个合法着法"。
* **置换表**：Zobrist 哈希 + 界类型（精确/上界/下界），跨着法保留，
  显著提高深层搜索的等效深度。
* **增量式棋型评估**：把棋盘按 4 个方向切成"长度为 K 的窗口"，用滑动窗口
  统计窗口内双方棋子数，按棋型权重计分。落子/悔棋只更新穿过该点的 4 条线，
  O(K) 而不是 O(N^2)，因此评估几乎不占时间。
* **候选着法生成 + 着法排序**：只考虑已有棋子 Chebyshev 距离 2 以内的空位，
  并按"落子收益"（自己的收益 + 略高于 1 倍的对手收益，鼓励封堵）排序后截断。
  收益表由窗口计数增量维护，查表 O(1)。
* **时间管理**：以 ``time_limit`` 的比例作为软截止时间，在搜索中以节点计数
  定期检查，超时立刻抛出内部异常并回退，绝不超时。

协议
----
    GomokuAI(player_id, board_size, win_length)
    get_move(board, last_opponent_move, time_limit) -> (row, col)

约定：0 = 空位，1 = 黑棋（先手），2 = 白棋；坐标 (row, col) 从 0 开始。
模块级 ``NAME`` 供裁判程序显示。
"""

from __future__ import annotations

import time

NAME = "AlphaBeta-IDS"

# ---------------------------------------------------------------- 常量

WIN_SCORE = 10 ** 8          # 连成 K 子的分值（远大于任何静态评估值）
INF = float("inf")
NEIGHBOR_RADIUS = 2          # 候选着法：已有棋子周围 2 格
MAX_CANDIDATES = 14          # 每层保留的候选着法上限（控制分支因子）
MAX_DEPTH = 12               # 迭代加深的深度上限
TIME_FRACTION = 0.70         # 实际使用的时限比例（留出安全余量）
MIN_BUDGET = 0.02            # 最短思考时间（秒）
TT_LIMIT = 400_000           # 置换表条目上限
OPPONENT_GAIN_PERCENT = 110  # 着法排序中"对手收益"的权重（百分比，>100 偏防守）


class _Timeout(Exception):
    """内部信号：搜索超过软截止时间，需要立刻回溯。"""


# ---------------------------------------------------------------- AI


class GomokuAI:
    """统一对战协议 v1 的 AI 实现。"""

    def __init__(self, player_id, board_size, win_length):
        try:
            pid = int(player_id)
        except (TypeError, ValueError):
            pid = 1
        if pid not in (1, 2):
            pid = 1
        self.player_id = pid
        self.opponent_id = 3 - pid

        self.board_size = max(1, int(board_size))
        self.win_length = max(1, int(win_length))
        self.N = self.board_size
        self.K = self.win_length

        self._build_tables()
        self._build_geometry()
        self._build_zobrist()

        self._tt = {}
        self._deadline = 0.0
        self._nodes = 0
        self._root_move = None
        # 供实验/报告使用的统计信息
        self.last_depth = 0        # 上一步实际完成的搜索深度
        self.last_nodes = 0        # 上一步搜索的节点数
        self.last_value = 0        # 上一步搜索的根节点估值

    # ------------------------------------------------------------ 预处理

    def _build_tables(self):
        """构造棋型权重表与三张查表（贡献 / 收益）。"""
        K = self.K
        # 单个窗口（长度 K）内我方有 c 子且对手无子时的分值。
        # 上限保证"所有窗口之和"仍显著小于 WIN_SCORE，胜负判定不会被静态评估淹没。
        cap = max(10 ** 4, WIN_SCORE // (4 * self.N * self.N + 100))
        w = [0] * (K + 1)
        for c in range(1, min(K, 10)):
            v = 10 ** c
            w[c] = v if v < cap else cap
        for c in range(10, K):
            w[c] = cap
        w[K] = WIN_SCORE
        self._weights = w

        n = K + 1
        t1 = [[0] * n for _ in range(n)]   # t1[c1][c2]：黑棋视角的窗口贡献
        t2 = [[0] * n for _ in range(n)]   # t2[c1][c2]：白棋视角的窗口贡献
        for a in range(n):
            for b in range(n):
                if b == 0:
                    t1[a][b] = w[a]
                if a == 0:
                    t2[a][b] = w[b]
        # d1/d2：在某个窗口里再落一子所带来的分值增量（用于着法排序）
        d1 = [[0] * n for _ in range(n)]
        d2 = [[0] * n for _ in range(n)]
        for a in range(n):
            for b in range(n):
                a2 = a + 1 if a < K else K
                b2 = b + 1 if b < K else K
                d1[a][b] = t1[a2][b] - t1[a][b]
                d2[a][b] = t2[a][b2] - t2[a][b]
        self._t1, self._t2 = t1, t2
        self._d1, self._d2 = d1, d2

    def _build_geometry(self):
        """预计算所有"长度 >= K 的直线"以及每个格子所属的窗口。"""
        N, K = self.N, self.K
        lines = []
        for r in range(N):                                  # 横
            lines.append([(r, c) for c in range(N)])
        for c in range(N):                                  # 竖
            lines.append([(r, c) for r in range(N)])
        for s in range(-(N - K), N - K + 1):                # ↘
            line = [(r, r - s) for r in range(N) if 0 <= r - s < N]
            if len(line) >= K:
                lines.append(line)
        for s in range(2 * N - 1):                          # ↗
            line = [(r, s - r) for r in range(N) if 0 <= s - r < N]
            if len(line) >= K:
                lines.append(line)

        cell_windows = {}
        wcells = []                                          # 每个窗口的格子（扁平下标）
        for line in lines:
            for start in range(len(line) - K + 1):
                cells = [r * N + c for (r, c) in line[start:start + K]]
                wi = len(wcells)
                wcells.append(cells)
                for idx in cells:
                    cell_windows.setdefault(idx, []).append(wi)
        self._wcells = wcells
        self._cell_windows = cell_windows
        self._nwin = len(wcells)

        # 每个格子周围（Chebyshev 距离 <= 2，不含自身）的格子，用于候选着法维护
        hood = []
        for r in range(N):
            for c in range(N):
                near = []
                for dr in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1):
                    rr = r + dr
                    if not (0 <= rr < N):
                        continue
                    for dc in range(-NEIGHBOR_RADIUS, NEIGHBOR_RADIUS + 1):
                        if dr == 0 and dc == 0:
                            continue
                        cc = c + dc
                        if 0 <= cc < N:
                            near.append(rr * N + cc)
                hood.append(near)
        self._hood_cells = hood

    def _build_zobrist(self):
        import random
        rnd = random.Random(0x5A17C0DE)
        self._zob = [[0, rnd.getrandbits(64), rnd.getrandbits(64)]
                     for _ in range(self.N * self.N)]

    # ------------------------------------------------------------ 状态

    def _setup(self, board):
        """把裁判传入的棋盘载入内部（扁平）表示，并初始化增量数据。"""
        N = self.N
        flat = [0] * (N * N)
        rows = len(board)
        for r in range(min(N, rows)):
            row = board[r]
            base = r * N
            for c in range(min(N, len(row))):
                v = row[c]
                if v:
                    flat[base + c] = v

        self._flat = flat
        self._wc1 = [0] * self._nwin
        self._wc2 = [0] * self._nwin
        self._score1 = 0
        self._score2 = 0
        self._hash = 0
        self._stones = 0
        self._hood = {}
        self._undo_stack = []
        self._win_flag = False

        # 初始收益表：所有窗口都是空的
        g = self._d1[0][0]
        self._gain1 = [0] * (N * N)
        self._gain2 = [0] * (N * N)
        if g:
            for cells in self._wcells:
                for idx in cells:
                    self._gain1[idx] += g
                    self._gain2[idx] += g

        for idx, v in enumerate(flat):
            if v:
                self._apply(idx, v)
        self._undo_stack.clear()

    # ------------------------------------------------------------ 落子 / 悔棋

    def _apply(self, idx, p):
        """在 idx 处落子 p，增量维护窗口计数、评估总分、着法收益表与邻域计数。"""
        K = self.K
        t1, t2, d1t, d2t = self._t1, self._t2, self._d1, self._d2
        wc1, wc2 = self._wc1, self._wc2
        g1, g2 = self._gain1, self._gain2
        wcells = self._wcells
        win = False

        self._flat[idx] = p
        self._hash ^= self._zob[idx][p]
        self._stones += 1

        for wi in self._cell_windows[idx]:
            a1 = wc1[wi]
            a2 = wc2[wi]
            n1 = a1 + 1 if p == 1 else a1
            n2 = a2 + 1 if p == 2 else a2
            self._score1 += t1[n1][n2] - t1[a1][a2]
            self._score2 += t2[n1][n2] - t2[a1][a2]
            dd1 = d1t[n1][n2] - d1t[a1][a2]
            dd2 = d2t[n1][n2] - d2t[a1][a2]
            if dd1 or dd2:
                for x in wcells[wi]:
                    g1[x] += dd1
                    g2[x] += dd2
            wc1[wi] = n1
            wc2[wi] = n2
            if (n1 if p == 1 else n2) >= K:
                win = True

        hood = self._hood
        for x in self._hood_cells[idx]:
            hood[x] = hood.get(x, 0) + 1

        self._undo_stack.append((idx, p))
        self._win_flag = win
        return win

    def _undo(self):
        """撤销最近一次落子（与 _apply 完全对称）。"""
        idx, p = self._undo_stack.pop()
        t1, t2, d1t, d2t = self._t1, self._t2, self._d1, self._d2
        wc1, wc2 = self._wc1, self._wc2
        g1, g2 = self._gain1, self._gain2
        wcells = self._wcells

        for wi in self._cell_windows[idx]:
            a1 = wc1[wi]
            a2 = wc2[wi]
            n1 = a1 - 1 if p == 1 else a1
            n2 = a2 - 1 if p == 2 else a2
            self._score1 += t1[n1][n2] - t1[a1][a2]
            self._score2 += t2[n1][n2] - t2[a1][a2]
            dd1 = d1t[n1][n2] - d1t[a1][a2]
            dd2 = d2t[n1][n2] - d2t[a1][a2]
            if dd1 or dd2:
                for x in wcells[wi]:
                    g1[x] += dd1
                    g2[x] += dd2
            wc1[wi] = n1
            wc2[wi] = n2

        hood = self._hood
        for x in self._hood_cells[idx]:
            hood[x] -= 1

        self._flat[idx] = 0
        self._hash ^= self._zob[idx][p]
        self._stones -= 1

    # ------------------------------------------------------------ 评估与着法生成

    def _evaluate(self, player):
        """静态评估：返回以 player 为视角的分值。"""
        if player == 1:
            return self._score1 - self._score2
        return self._score2 - self._score1

    def _generate(self, player, tt_move=None):
        """生成候选着法（扁平下标），按收益降序，截断到 MAX_CANDIDATES。"""
        flat = self._flat
        g1, g2 = self._gain1, self._gain2
        if player == 1:
            gp_tab, go_tab = g1, g2
        else:
            gp_tab, go_tab = g2, g1
        items = []
        w = OPPONENT_GAIN_PERCENT
        for idx, cnt in self._hood.items():
            if cnt > 0 and flat[idx] == 0:
                gp = gp_tab[idx]
                go = go_tab[idx]
                items.append((gp + (go * w) // 100, idx))
        if not items:
            return []
        items.sort(reverse=True)
        keep = items[:MAX_CANDIDATES]
        if tt_move is not None and flat[tt_move] == 0:
            if any(m == tt_move for _, m in keep):
                keep = [(s, m) for (s, m) in keep if m != tt_move]
                keep.insert(0, (0, tt_move))
            else:
                keep.insert(0, (0, tt_move))
        return [idx for _, idx in keep]

    # ------------------------------------------------------------ 搜索

    def _negamax(self, depth, alpha, beta, player, ply):
        if (self._nodes & 255) == 0 and time.perf_counter() >= self._deadline:
            raise _Timeout
        self._nodes += 1

        alpha_orig = alpha
        key = self._hash
        tt = self._tt
        entry = tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_flag, e_val, e_move = entry
            tt_move = e_move
            if e_depth >= depth:
                if e_flag == 0:
                    return e_val, e_move
                if e_flag == 1 and e_val <= alpha:
                    return e_val, e_move
                if e_flag == 2 and e_val >= beta:
                    return e_val, e_move

        if depth <= 0:
            return self._evaluate(player), None

        moves = self._generate(player, tt_move)
        if not moves:
            return 0, None

        best_val = -INF
        best_move = moves[0]
        for mv in moves:
            self._apply(mv, player)
            if self._win_flag:
                self._undo()
                best_val = WIN_SCORE - ply
                best_move = mv
                break
            val, _ = self._negamax(depth - 1, -beta, -alpha, 3 - player, ply + 1)
            val = -val
            self._undo()
            if val > best_val:
                best_val = val
                best_move = mv
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                break

        if len(tt) < TT_LIMIT:
            if best_val <= alpha_orig:
                flag = 1        # 上界
            elif best_val >= beta:
                flag = 2        # 下界
            else:
                flag = 0        # 精确值
            tt[key] = (depth, flag, best_val, best_move)
        return best_val, best_move

    def _search_root(self, depth, player):
        moves = self._generate(player, self._root_move)
        best_val = -INF
        best_move = moves[0]
        alpha = -INF
        for mv in moves:
            self._apply(mv, player)
            if self._win_flag:
                self._undo()
                return WIN_SCORE, mv
            val, _ = self._negamax(depth - 1, -INF, -alpha, 3 - player, 1)
            val = -val
            self._undo()
            if val > best_val:
                best_val = val
                best_move = mv
            if best_val > alpha:
                alpha = best_val
        return best_val, best_move

    # ------------------------------------------------------------ 对外接口

    def get_move(self, board, last_opponent_move=None, time_limit=5.0):
        """协议接口：返回本步落子 (row, col)。保证在时限内返回合法着法。"""
        start = time.perf_counter()
        try:
            limit = float(time_limit)
        except (TypeError, ValueError):
            limit = 5.0
        if not (limit > 0):
            limit = 5.0
        budget = max(MIN_BUDGET, limit * TIME_FRACTION)
        self._deadline = start + budget

        self._nodes = 0
        self._setup(board)
        player = self.player_id
        opponent = self.opponent_id
        N = self.N

        # 1) 空棋盘：天元
        if self._stones == 0:
            mid = N // 2
            self.last_depth = 0
            self.last_nodes = 0
            self.last_value = 0
            return (mid, mid)

        moves = self._generate(player, None)
        if not moves:                      # 理论上的兜底：任意空位
            for idx, v in enumerate(self._flat):
                if v == 0:
                    return divmod(idx, N)
            return (0, 0)

        # 2) 自己能立即成 K 连：直接赢
        for mv in moves:
            self._apply(mv, player)
            win = self._win_flag
            self._undo()
            if win:
                self.last_depth = 1
                self.last_nodes = len(moves)
                self.last_value = WIN_SCORE
                return divmod(mv, N)

        # 3) 对手能立即成 K 连：必须封堵（若有多处则已是必败，尽力而为）
        for mv in moves:
            self._apply(mv, opponent)
            win = self._win_flag
            self._undo()
            if win:
                self.last_depth = 2
                self.last_nodes = len(moves) * 2
                self.last_value = -WIN_SCORE // 2
                return divmod(mv, N)

        # 4) 迭代加深
        best = moves[0]
        self._root_move = best
        for depth in range(2, MAX_DEPTH + 1):
            if time.perf_counter() >= self._deadline:
                break
            try:
                val, mv = self._search_root(depth, player)
            except _Timeout:
                break
            if mv is not None:
                best = mv
                self._root_move = mv
                self.last_depth = depth
                self.last_nodes = self._nodes
                self.last_value = val
            if val >= WIN_SCORE - 10000:       # 已找到必胜线路
                break
            if val <= -WIN_SCORE + 10000:      # 必败，继续加深也无意义
                break
        return divmod(best, N)
