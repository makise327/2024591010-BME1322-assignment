#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experiments.py -- 报告所需的对比实验（与 arena.py 同一协议，自带计时/深度统计）

子命令
------
    python experiments.py vs-random [--games 20] [--time 1.0]
    python experiments.py selfplay  [--time 0.5]
    python experiments.py configs   [--games 10] [--time 1.0]
    python experiments.py depth     [--time 1.0]
    python experiments.py all

协议一致性
----------
* 通过 ``get_move(board, last_opponent_move, time_limit)`` 调用，传入棋盘副本；
* 超时 / 非法落子 / 抛异常一律判负（与 arena.py 相同）；
* 记录每步思考时间与搜索深度（AI 暴露 last_depth / last_nodes）。

公平性
------
自我对战与强弱对比使用**固定开局集**（见 OPENINGS_15），每组开局各下一局，
强弱对比时同一开局交换先后手各下一局（配对比较），避免"随机开局"带来的偏差。
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gomoku_game import BLACK, WHITE, Board, other_player  # noqa: E402

AI_FILE = HERE / "gomoku_ai.py"
RANDOM_AI_FILE = HERE / "random_ai.py"

# 15x15 常用开局（黑先）。覆盖天元单独开局、贴身应对、斜向应对与稍偏的一手，
# 使对局既可比又不至于完全重复。
OPENINGS_15 = [
    [(BLACK, 7, 7)],
    [(BLACK, 7, 7), (WHITE, 7, 8)],
    [(BLACK, 7, 7), (WHITE, 6, 7)],
    [(BLACK, 7, 7), (WHITE, 6, 6)],
    [(BLACK, 6, 7), (WHITE, 7, 7)],
    [(BLACK, 7, 7), (WHITE, 7, 8), (BLACK, 7, 9)],
]

_seq = [0]


def load_module(path, tag=""):
    """把 AI 文件作为独立模块加载（便于同时存在多个变体）。"""
    _seq[0] += 1
    name = f"_exp_ai_{tag}{_seq[0]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Player:
    """把 AI 包装成实验用选手，负责计时、深度记录与协议校验。"""

    def __init__(self, module, color, board_size, win_length, time_limit):
        self.name = getattr(module, "NAME", Path(module.__file__).stem)
        self.color = color
        self.time_limit = time_limit
        self.times = []
        self.depths = []
        self.nodes = []
        self.fault = None
        self.ai = module.GomokuAI(color, board_size, win_length)

    def move(self, board):
        grid = [row[:] for row in board.grid]
        start = time.perf_counter()
        try:
            mv = self.ai.get_move(grid, board.last_move, self.time_limit)
        except BaseException as exc:                       # noqa: BLE001
            self.times.append(time.perf_counter() - start)
            self.fault = f"exception: {exc!r}"
            return None
        elapsed = time.perf_counter() - start
        self.times.append(elapsed)
        self.depths.append(getattr(self.ai, "last_depth", 0))
        self.nodes.append(getattr(self.ai, "last_nodes", 0))
        if elapsed > self.time_limit:
            self.fault = f"timeout ({elapsed:.2f}s)"
            return None
        if (not isinstance(mv, (tuple, list)) or len(mv) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool)
                           for v in mv)):
            self.fault = f"bad return value: {mv!r}"
            return None
        mv = (int(mv[0]), int(mv[1]))
        if not board.is_legal(*mv):
            self.fault = f"illegal move: {mv}"
            return None
        return mv


def play_game(mod_black, mod_white, board_size, win_length, time_limit,
              opening=None):
    """进行一局。opening 为 [(color, row, col), ...]，对局开始前预先摆好。"""
    board = Board(board_size, win_length)
    players = {
        BLACK: Player(mod_black, BLACK, board_size, win_length, time_limit),
        WHITE: Player(mod_white, WHITE, board_size, win_length, time_limit),
    }
    for color, r, c in (opening or []):
        board.place(r, c, color)

    loser = None
    while not board.is_over():
        p = players[board.current]
        mv = p.move(board)
        if mv is None:
            loser = p.color
            break
        board.place(mv[0], mv[1])

    if loser is not None:
        winner = other_player(loser)
        reason = f"{players[loser].name}: {players[loser].fault}"
    else:
        winner, reason = board.result()

    return {
        "winner": winner,
        "reason": reason,
        "moves": board.move_count,
        "times": {BLACK: players[BLACK].times, WHITE: players[WHITE].times},
        "depths": {BLACK: players[BLACK].depths, WHITE: players[WHITE].depths},
        "nodes": {BLACK: players[BLACK].nodes, WHITE: players[WHITE].nodes},
        "board": board,
    }


def _flat(rec, field, color=None):
    if color is None:
        return [t for v in rec[field].values() for t in v]
    return rec[field][color]


# ---------------------------------------------------------------- 实验一

def exp_vs_random(games=20, board_size=15, win_length=5, time_limit=1.0,
                  rng=None, label="15x15, K=5"):
    rng = rng or random.Random(20261011)
    ai_mod = load_module(AI_FILE, "ai")
    rnd_mod = load_module(RANDOM_AI_FILE, "rnd")

    wins = draws = losses = 0
    times, depths, nodes = [], [], []
    move_counts = []
    rows = []
    for g in range(games):
        ai_is_black = (g % 2 == 0)
        if ai_is_black:
            rec = play_game(ai_mod, rnd_mod, board_size, win_length,
                            time_limit, None)
            ai_color = BLACK
        else:
            rec = play_game(rnd_mod, ai_mod, board_size, win_length,
                            time_limit, None)
            ai_color = WHITE
        if rec["winner"] == ai_color:
            wins += 1
        elif rec["winner"] == 0:
            draws += 1
        else:
            losses += 1
        times.extend(_flat(rec, "times", ai_color))
        depths.extend(_flat(rec, "depths", ai_color))
        nodes.extend(_flat(rec, "nodes", ai_color))
        move_counts.append(rec["moves"])
        rows.append((g + 1, "黑" if ai_is_black else "白", rec["winner"],
                     rec["reason"], rec["moves"]))

    avg = sum(times) / len(times)
    avg_depth = sum(depths) / len(depths)
    avg_nodes = sum(nodes) / len(nodes)
    print(f"\n## 实验一：AI vs random_ai（{label}，每步限时 {time_limit}s，"
          f"共 {games} 局）\n")
    print(f"- 战绩：**{wins} 胜 {losses} 负 {draws} 平**，胜率 "
          f"{wins / games * 100:.1f}%")
    print(f"- 平均每步思考时间：**{avg:.3f}s**（最短 {min(times):.3f}s，最长 "
          f"{max(times):.3f}s，共 {len(times)} 步）")
    print(f"- 平均搜索深度：**{avg_depth:.1f} 层**，平均搜索节点数：{avg_nodes:.0f}")
    print(f"- 平均对局长度：{statistics.mean(move_counts):.1f} 手")
    print("\n| 局号 | AI 执 | 获胜方 | 结束原因 | 手数 |")
    print("| --- | --- | --- | --- | --- |")
    for g, color, winner, reason, moves in rows:
        ai_color = BLACK if color == "黑" else WHITE
        if winner == 0:
            wname = "和棋"
        else:
            wname = "AI" if winner == ai_color else "random_ai"
        print(f"| {g} | {color} | {wname} | {reason} | {moves} |")
    return dict(wins=wins, losses=losses, draws=draws, avg_time=avg,
                avg_moves=statistics.mean(move_counts), avg_depth=avg_depth)


# ---------------------------------------------------------------- 实验二

def exp_selfplay(openings=None, board_size=15, win_length=5, time_limit=0.5):
    openings = openings or OPENINGS_15
    mod_a = load_module(AI_FILE, "selfA")
    mod_b = load_module(AI_FILE, "selfB")

    black_wins = white_wins = draws = 0
    lengths, times, depths = [], [], []
    rows = []
    for i, op in enumerate(openings):
        if i % 2 == 0:
            rec = play_game(mod_a, mod_b, board_size, win_length, time_limit, op)
        else:
            rec = play_game(mod_b, mod_a, board_size, win_length, time_limit, op)
        if rec["winner"] == BLACK:
            black_wins += 1
        elif rec["winner"] == WHITE:
            white_wins += 1
        else:
            draws += 1
        lengths.append(rec["moves"])
        times.extend(_flat(rec, "times"))
        depths.extend(_flat(rec, "depths"))
        rows.append((i + 1, op, rec["winner"], rec["reason"], rec["moves"]))

    avg = sum(times) / len(times)
    print(f"\n## 实验二：自我对战（{board_size}x{board_size}, K={win_length}，"
          f"每步限时 {time_limit}s，共 {len(openings)} 局，固定开局集）\n")
    print(f"- **先手（黑）胜 {black_wins} 局，后手（白）胜 {white_wins} 局，"
          f"和棋 {draws} 局**")
    print(f"- 平均对局长度：**{statistics.mean(lengths):.1f} 手**（最短 "
          f"{min(lengths)}，最长 {max(lengths)}）")
    print(f"- 平均每步思考时间：{avg:.3f}s，平均搜索深度："
          f"{sum(depths) / len(depths):.1f} 层")
    print("\n| 局号 | 开局 | 获胜方 | 结束原因 | 手数 |")
    print("| --- | --- | --- | --- | --- |")
    for g, op, winner, reason, moves in rows:
        op_txt = " ".join(f"{'黑' if c == BLACK else '白'}({r},{cc})"
                          for c, r, cc in op)
        wname = {BLACK: "黑（先手）", WHITE: "白（后手）", 0: "和棋"}[winner]
        print(f"| {g} | {op_txt} | {wname} | {reason} | {moves} |")
    return dict(black_wins=black_wins, white_wins=white_wins, draws=draws,
                avg_moves=statistics.mean(lengths), avg_time=avg)


# ---------------------------------------------------------------- 实验三

def exp_configs(games=10, time_limit=1.0, rng=None,
                configs=((15, 5), (9, 4), (9, 5), (13, 6))):
    rng = rng or random.Random(7)
    print("\n## 实验三：不同 (N, K) 配置下的表现（对手：random_ai）\n")
    print("| 配置 | 战绩 | 胜率 | 平均每步耗时 | 平均搜索深度 | 平均手数 |")
    print("| --- | --- | --- | --- | --- | --- |")
    out = []
    for (n, k) in configs:
        ai_mod = load_module(AI_FILE, "cfg")
        rnd_mod = load_module(RANDOM_AI_FILE, "cfgr")
        wins = losses = draws = 0
        times, depths, lengths = [], [], []
        for g in range(games):
            ai_is_black = (g % 2 == 0)
            if ai_is_black:
                rec = play_game(ai_mod, rnd_mod, n, k, time_limit, None)
                ai_color = BLACK
            else:
                rec = play_game(rnd_mod, ai_mod, n, k, time_limit, None)
                ai_color = WHITE
            if rec["winner"] == ai_color:
                wins += 1
            elif rec["winner"] == 0:
                draws += 1
            else:
                losses += 1
            times.extend(_flat(rec, "times", ai_color))
            depths.extend(_flat(rec, "depths", ai_color))
            lengths.append(rec["moves"])
        avg_t = sum(times) / len(times)
        avg_d = sum(depths) / len(depths)
        print(f"| {n}x{n}, K={k} | {wins} 胜 {losses} 负 {draws} 平 | "
              f"{wins / games * 100:.0f}% | {avg_t:.3f}s | {avg_d:.1f} | "
              f"{statistics.mean(lengths):.1f} |")
        out.append(dict(config=(n, k), wins=wins, losses=losses, draws=draws,
                        avg_time=avg_t, avg_depth=avg_d,
                        avg_moves=statistics.mean(lengths)))
    return out


# ---------------------------------------------------------------- 实验四

def exp_depth(openings=None, board_size=15, win_length=5, time_limit=1.0):
    """迭代加深（完整搜索） vs 固定深度 2：同一开局交换先后手配对比较。"""
    openings = openings or OPENINGS_15[:5]
    strong = load_module(AI_FILE, "strong")
    weak = load_module(AI_FILE, "weak")
    weak.MAX_DEPTH = 2                # 只搜 2 层，不做迭代加深

    score = {"strong": 0.0, "weak": 0.0, "draw": 0}
    lengths = []
    rows = []
    g = 0
    for op in openings:
        for strong_black in (True, False):
            g += 1
            if strong_black:
                rec = play_game(strong, weak, board_size, win_length,
                                time_limit, op)
                strong_color = BLACK
            else:
                rec = play_game(weak, strong, board_size, win_length,
                                time_limit, op)
                strong_color = WHITE
            if rec["winner"] == 0:
                score["draw"] += 1
                wname = "和棋"
            elif rec["winner"] == strong_color:
                score["strong"] += 1
                wname = "完整搜索"
            else:
                score["weak"] += 1
                wname = "固定深度2"
            lengths.append(rec["moves"])
            rows.append((g, op, "黑" if strong_black else "白", wname,
                         rec["reason"], rec["moves"]))

    print(f"\n## 实验四：迭代加深 vs 固定深度 2（{board_size}x{board_size}, "
          f"K={win_length}，每步限时 {time_limit}s，配对比较）\n")
    print(f"- 总比分：**完整搜索 {score['strong']:.0f} : {score['weak']:.0f} "
          f"固定深度 2**（和棋 {score['draw']} 局）")
    print(f"- 平均对局长度：{statistics.mean(lengths):.1f} 手")
    print("\n| 局号 | 开局 | 完整搜索执 | 获胜方 | 结束原因 | 手数 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for g, op, color, wname, reason, moves in rows:
        op_txt = " ".join(f"{'黑' if c == BLACK else '白'}({r},{cc})"
                          for c, r, cc in op)
        print(f"| {g} | {op_txt} | {color} | {wname} | {reason} | {moves} |")
    return score


# ---------------------------------------------------------------- 入口

def main():
    parser = argparse.ArgumentParser(description="五子棋 AI 对比实验")
    parser.add_argument("task", choices=("vs-random", "selfplay", "configs",
                                         "depth", "all"))
    parser.add_argument("--games", type=int, default=None)
    parser.add_argument("--time", type=float, default=None)
    parser.add_argument("--no-selftest", action="store_true",
                        help="all 模式下跳过自我对战")
    args = parser.parse_args()

    if args.task in ("vs-random", "all"):
        exp_vs_random(games=args.games or 20, time_limit=args.time or 1.0)
    if args.task in ("selfplay", "all"):
        exp_selfplay(time_limit=args.time or 0.5)
    if args.task in ("configs", "all"):
        exp_configs(games=args.games or 10, time_limit=args.time or 1.0)
    if args.task in ("depth", "all"):
        exp_depth(time_limit=args.time or 1.0)


if __name__ == "__main__":
    main()
