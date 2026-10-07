#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main_cli.py —— 广义五子棋命令行程序

三种模式
--------
1. 人人对战（pvp）：两名玩家轮流输入坐标落子。
2. 人机对战（pve）：玩家执黑或白，另一方由 gomoku_ai.py 驱动。
3. 机机对战（eve）：加载两份符合统一协议的 AI 文件自动对局。

示例
----
    python main_cli.py --mode pvp --board 15 --win 5
    python main_cli.py --mode pve --player black --ai gomoku_ai.py --time 5
    python main_cli.py --mode eve --ai gomoku_ai.py --ai2 random_ai.py --games 2

对局中输入：
    "7 7"   落子到第 7 行第 7 列（从 0 开始）
    "u"     悔棋（人机模式下会连同 AI 的一手一起撤销）
    "p"     重新打印棋盘
    "q"     退出
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gomoku_game import (BLACK, WHITE, Board, PLAYER_NAME, other_player,
                         validate_config)
from ai_loader import AIPlayer, load_ai

HERE = Path(__file__).resolve().parent
DEFAULT_AI = HERE / "gomoku_ai.py"
DEFAULT_RANDOM_AI = HERE / "random_ai.py"


# ---------------------------------------------------------------- 输出

def show(board, message=""):
    print()
    if message:
        print(message)
    print(f"棋盘 {board.board_size}x{board.board_size}  连珠 {board.win_length}"
          f"   第 {board.move_count + 1} 手：{PLAYER_NAME[board.current]}")
    print(board)


def announce_result(board):
    winner, reason = board.result()
    if reason == "draw":
        print("\n=== 和棋（棋盘下满） ===")
    elif winner:
        print(f"\n=== {PLAYER_NAME[winner]} 获胜（{reason}，共 {board.move_count} 手） ===")
    if board.win_line:
        line = " ".join(f"({r},{c})" for r, c in board.win_line)
        print(f"获胜连线：{line}")


# ---------------------------------------------------------------- 人类输入

def ask_human(board):
    """读取人类玩家输入，返回 (row, col) 或 None（表示退出）。"""
    n = board.board_size
    while True:
        try:
            raw = input(f"[{PLAYER_NAME[board.current]}] 请输入落子 行 列 "
                        f"(0~{n - 1})，u=悔棋 p=棋盘 q=退出 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            return None
        if low in ("u", "undo"):
            return "undo"
        if low in ("p", "print", "b", "board"):
            return "print"
        if low in ("h", "help", "?"):
            print("输入两个 0 起始的整数，如 '7 7'；u=悔棋，p=看棋盘，q=退出。")
            continue
        parts = raw.replace(",", " ").split()
        if len(parts) != 2:
            print("格式不对，请输入两个整数，例如：7 7")
            continue
        try:
            row, col = int(parts[0]), int(parts[1])
        except ValueError:
            print("坐标必须是整数。")
            continue
        if not board.in_bounds(row, col):
            print(f"坐标越界，合法范围是 0~{n - 1}。")
            continue
        if not board.is_legal(row, col):
            print("该位置已有棋子，请重新选择。")
            continue
        return (row, col)


# ---------------------------------------------------------------- 对局

def ai_turn(board, player, verbose=True):
    """让 AIPlayer 走一步，返回 (ok, message)。"""
    move, elapsed, error = player.move(board.grid, board.last_move)
    if error:
        print(f"  !! {player.name} 违规：{error}（按裁判规则直接判负）")
        return False, error
    row, col = move
    if not board.is_legal(row, col):
        msg = f"非法落子 ({row}, {col})"
        print(f"  !! {player.name} {msg}（按裁判规则直接判负）")
        return False, msg
    board.place(row, col)
    if verbose:
        print(f"  {player.name} -> ({row}, {col})  用时 {elapsed:.2f}s")
    return True, f"{elapsed:.2f}"


def play_pvp(board_size, win_length, show_every_move=True):
    board = Board(board_size, win_length)
    if show_every_move:
        show(board, "=== 人人对战开始（黑先） ===")
    while not board.is_over():
        choice = ask_human(board)
        if choice is None:
            print("已退出对局。")
            return board
        if choice == "undo":
            print("悔棋成功。" if board.undo() else "没有可撤销的着法。")
            continue
        if choice == "print":
            show(board)
            continue
        board.place(*choice)
        show(board)
    announce_result(board)
    return board


def play_pve(board_size, win_length, human_color, ai_path, time_limit,
             show_every_move=True):
    board = Board(board_size, win_length)
    try:
        cls, name, _ = load_ai(ai_path)
    except Exception as exc:
        print(f"加载 AI 失败：{exc}")
        return board
    ai_color = other_player(human_color)
    ai = AIPlayer(cls, name, ai_color, board_size, win_length, time_limit)
    if ai.error:
        print(f"AI 初始化失败：{ai.error}")
        return board
    print(f"=== 人机对战：你执 {PLAYER_NAME[human_color]}，{name} 执 "
          f"{PLAYER_NAME[ai_color]}，每步限时 {time_limit}s ===")
    if show_every_move:
        show(board)

    while not board.is_over():
        if board.current == human_color:
            choice = ask_human(board)
            if choice is None:
                print("已退出对局。")
                return board
            if choice == "undo":
                # 撤销自己 + AI 各一手
                board.undo()
                if board.current != human_color and board.moves:
                    board.undo()
                print("悔棋成功。" if board.current == human_color else "没有可撤销的着法。")
                continue
            if choice == "print":
                show(board)
                continue
            board.place(*choice)
            show(board)
        else:
            print(f"[{name}] 思考中（限时 {time_limit}s）……")
            ok, _ = ai_turn(board, ai)
            if not ok:
                print(f"=== {PLAYER_NAME[human_color]} 获胜（对手违规） ===")
                return board
            show(board)
    announce_result(board)
    return board


def play_eve(board_size, win_length, ai_a_path, ai_b_path, time_limit, games,
             quiet=True):
    """两份 AI 自动对局，交换先后手。返回 (score_a, score_b, records)。"""
    cls_a, name_a, _ = load_ai(ai_a_path)
    cls_b, name_b, _ = load_ai(ai_b_path)
    score = {name_a: 0.0, name_b: 0.0}
    records = []

    for g in range(games):
        board = Board(board_size, win_length)
        a_is_black = (g % 2 == 0)
        colors = {BLACK: (cls_a, name_a) if a_is_black else (cls_b, name_b),
                  WHITE: (cls_b, name_b) if a_is_black else (cls_a, name_a)}
        players = {}
        for color, (cls, name) in colors.items():
            players[color] = AIPlayer(cls, name, color, board_size,
                                      win_length, time_limit)
        print(f"\n=== 第 {g + 1} 局：{colors[BLACK][1]} (X,先手) vs "
              f"{colors[WHITE][1]} (O,后手) | {board_size}x{board_size}, "
              f"K={win_length}, {time_limit}s ===")
        if not quiet:
            show(board)
        illegal = 0
        while not board.is_over():
            color = board.current
            p = players[color]
            ok, _ = ai_turn(board, p, verbose=not quiet)
            if not ok:
                illegal = other_player(color)
                break
            if not quiet:
                show(board)
        if illegal:
            win_name = colors[other_player(illegal)][1]
            lose_name = colors[illegal][1]
            score[win_name] += 1.0
            reason = f"{lose_name} 违规判负"
            winner_name = win_name
        else:
            winner, reason = board.result()
            if winner == 0:
                winner_name = None
                score[name_a] += 0.5
                score[name_b] += 0.5
            else:
                winner_name = colors[winner][1]
                score[winner_name] += 1.0
        records.append({
            "game": g + 1,
            "black": colors[BLACK][1],
            "white": colors[WHITE][1],
            "winner": winner_name,
            "reason": reason,
            "moves": board.move_count,
        })
        print(f"  结果：{winner_name or '和棋'}（{reason}），共 {board.move_count} 手")
        if not quiet:
            print(board)

    print("\n" + "=" * 22 + " 比赛结果 " + "=" * 22)
    for rec in records:
        print(f"Game {rec['game']}: {rec['black']} (X) vs {rec['white']} (O) -> "
              f"{rec['winner'] or 'Draw'} [{rec['reason']}], {rec['moves']} moves")
    print(f"Match score: {name_a} {score[name_a]:.1f} : "
          f"{score[name_b]:.1f} {name_b}")
    return score[name_a], score[name_b], records


# ---------------------------------------------------------------- 入口

def build_parser():
    p = argparse.ArgumentParser(
        description="广义五子棋（BME1322 Assignment 1）命令行程序",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=("pvp", "pve", "eve"), default="pvp",
                   help="对战模式：pvp=人人，pve=人机，eve=机机")
    p.add_argument("--board", type=int, default=15, help="棋盘边长 N")
    p.add_argument("--win", type=int, default=5, help="连珠数 K")
    p.add_argument("--ai", default=str(DEFAULT_AI), help="AI 文件路径（pve/eve 使用）")
    p.add_argument("--ai2", default=str(DEFAULT_RANDOM_AI),
                   help="第二个 AI 文件路径（eve 使用）")
    p.add_argument("--player", choices=("black", "white"), default="black",
                   help="人机模式下人类执棋颜色")
    p.add_argument("--time", type=float, default=5.0, help="AI 每步时限（秒）")
    p.add_argument("--games", type=int, default=2, help="机机模式的对局数")
    p.add_argument("--quiet", action="store_true",
                   help="机机模式只输出结果，不逐步打印棋盘")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        validate_config(args.board, args.win)
    except ValueError as exc:
        print(f"配置错误：{exc}")
        return 2

    if args.mode == "pvp":
        play_pvp(args.board, args.win)
    elif args.mode == "pve":
        human = BLACK if args.player == "black" else WHITE
        play_pve(args.board, args.win, human, args.ai, args.time)
    else:
        play_eve(args.board, args.win, args.ai, args.ai2, args.time,
                 args.games, quiet=args.quiet)
        # 机机模式结束后不留悬念，直接结束
    return 0


if __name__ == "__main__":
    sys.exit(main())
