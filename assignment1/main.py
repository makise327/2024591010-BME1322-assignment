#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main.py —— 广义五子棋统一入口

默认启动图形界面（gui.py）；若环境中没有可用的 Tkinter，则自动回退到
命令行界面（main_cli.py）。也可以用 --cli 强制使用命令行。

    python main.py                                  # 图形界面，人机对战
    python main.py --mode pvp                       # 图形界面，人人对战
    python main.py --board 9 --win 4                # 9x9 棋盘，四连
    python main.py --cli --mode eve --games 2       # 命令行机机对战
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def build_parser():
    p = argparse.ArgumentParser(
        description="广义五子棋（BME1322 Assignment 1）统一入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", choices=("pvp", "pve", "eve"), default="pve",
                   help="对战模式：pvp=人人，pve=人机，eve=机机")
    p.add_argument("--board", type=int, default=15, help="棋盘边长 N")
    p.add_argument("--win", type=int, default=5, help="连珠数 K")
    p.add_argument("--ai", default=str(HERE / "gomoku_ai.py"), help="AI 文件路径")
    p.add_argument("--ai2", default=str(HERE / "random_ai.py"), help="第二个 AI 文件")
    p.add_argument("--time", type=float, default=5.0, help="AI 每步时限（秒）")
    p.add_argument("--player", choices=("black", "white"), default="black",
                   help="人机模式下人类执棋颜色")
    p.add_argument("--games", type=int, default=2, help="机机模式对局数")
    p.add_argument("--quiet", action="store_true", help="机机模式只输出结果")
    p.add_argument("--cli", action="store_true", help="强制使用命令行界面")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    if not args.cli:
        try:
            import gui
            return gui.run(args.board, args.win, args.ai, args.ai2,
                           args.time, args.mode)
        except Exception as exc:                      # 无显示环境 / 无 Tkinter
            print(f"[提示] 图形界面不可用（{exc}），改用命令行界面。")

    import main_cli
    cli_argv = ["--mode", args.mode, "--board", str(args.board),
                "--win", str(args.win), "--ai", args.ai, "--ai2", args.ai2,
                "--time", str(args.time), "--player", args.player,
                "--games", str(args.games)]
    if args.quiet:
        cli_argv.append("--quiet")
    return main_cli.main(cli_argv)


if __name__ == "__main__":
    sys.exit(main())
