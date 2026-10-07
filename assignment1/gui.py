#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gui.py —— 广义五子棋图形界面（Tkinter 实现，Python 标准库自带）

支持三种模式（人人 / 人机 / 机机），棋盘大小 N 与连珠数 K 均可在界面上配置，
与命令行版本共用 gomoku_game.py 的棋局逻辑与 ai_loader.py 的协议加载器。

运行：python gui.py   或   python main.py
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from gomoku_game import (BLACK, EMPTY, WHITE, Board, PLAYER_NAME,
                         other_player, validate_config)
from ai_loader import AIPlayer, load_ai

HERE = Path(__file__).resolve().parent

COLOR_BG = "#e8b96a"          # 棋盘底色
COLOR_LINE = "#5b3a12"
COLOR_BLACK = "#1a1a1a"
COLOR_WHITE = "#fdfdfd"
COLOR_LAST = "#d62828"        # 最后一手标记
COLOR_WIN = "#2a9d8f"         # 获胜连线高亮


class GomokuGUI:
    """五子棋图形界面主窗口。"""

    def __init__(self, root, board_size=15, win_length=5,
                 ai_path=None, ai2_path=None, time_limit=5.0, mode="pve"):
        self.root = root
        self.root.title("广义五子棋 — BME1322 Assignment 1")
        self.root.resizable(False, False)

        self.ai_path = tk.StringVar(value=str(ai_path or HERE / "gomoku_ai.py"))
        self.ai2_path = tk.StringVar(value=str(ai2_path or HERE / "random_ai.py"))
        self.time_limit = tk.DoubleVar(value=time_limit)
        self.board_size_var = tk.IntVar(value=board_size)
        self.win_length_var = tk.IntVar(value=win_length)
        self.mode_var = tk.StringVar(value=mode)          # pvp / pve / eve
        self.human_color_var = tk.StringVar(value="black")
        self.status_var = tk.StringVar(value="准备就绪")

        self.cell = 36
        self.margin = 28
        self.board = Board(board_size, win_length)
        self.players = {}
        self.human_color = BLACK
        self.busy = False
        self.ai_queue = queue.Queue()

        self._build_widgets()
        self.new_game()

    # ------------------------------------------------------------ 界面

    def _build_widgets(self):
        main = ttk.Frame(self.root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")

        side = ttk.Frame(main, padding=(12, 0, 0, 0))
        side.grid(row=0, column=1, sticky="n")

        self.canvas = tk.Canvas(main, bg=COLOR_BG, highlightthickness=0)
        self.canvas.grid(row=0, column=0)
        self.canvas.bind("<Button-1>", self.on_click)

        # ---- 模式
        box = ttk.LabelFrame(side, text="对战模式", padding=8)
        box.pack(fill="x", pady=(0, 8))
        for text, value in (("人人对战", "pvp"), ("人机对战", "pve"),
                            ("机机对战", "eve")):
            ttk.Radiobutton(box, text=text, value=value,
                            variable=self.mode_var,
                            command=self.new_game).pack(anchor="w")
        row = ttk.Frame(box)
        row.pack(anchor="w", pady=(6, 0))
        ttk.Label(row, text="人类执：").pack(side="left")
        ttk.Radiobutton(row, text="黑", value="black",
                        variable=self.human_color_var,
                        command=self.new_game).pack(side="left")
        ttk.Radiobutton(row, text="白", value="white",
                        variable=self.human_color_var,
                        command=self.new_game).pack(side="left")

        # ---- 棋盘配置
        box = ttk.LabelFrame(side, text="棋盘配置 (N, K)", padding=8)
        box.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(box)
        row.pack(anchor="w")
        ttk.Label(row, text="棋盘边长 N：").pack(side="left")
        ttk.Spinbox(row, from_=3, to=25, width=4,
                    textvariable=self.board_size_var).pack(side="left")
        row = ttk.Frame(box)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="连珠数 K：").pack(side="left")
        ttk.Spinbox(row, from_=3, to=25, width=4,
                    textvariable=self.win_length_var).pack(side="left")
        ttk.Button(box, text="应用配置 / 新对局",
                   command=self.new_game).pack(fill="x", pady=(8, 0))

        # ---- AI 配置
        box = ttk.LabelFrame(side, text="AI 设置", padding=8)
        box.pack(fill="x", pady=(0, 8))
        ttk.Label(box, text="AI 文件（先手/机机 A）").pack(anchor="w")
        ttk.Entry(box, textvariable=self.ai_path, width=28).pack(fill="x")
        ttk.Button(box, text="浏览…",
                   command=lambda: self.pick_file(self.ai_path)).pack(anchor="e")
        ttk.Label(box, text="第二个 AI（机机 B）").pack(anchor="w", pady=(6, 0))
        ttk.Entry(box, textvariable=self.ai2_path, width=28).pack(fill="x")
        ttk.Button(box, text="浏览…",
                   command=lambda: self.pick_file(self.ai2_path)).pack(anchor="e")
        row = ttk.Frame(box)
        row.pack(anchor="w", pady=(6, 0))
        ttk.Label(row, text="每步时限(秒)：").pack(side="left")
        ttk.Spinbox(row, from_=0.1, to=60.0, increment=0.5, width=6,
                    textvariable=self.time_limit).pack(side="left")

        # ---- 操作
        box = ttk.LabelFrame(side, text="操作", padding=8)
        box.pack(fill="x")
        ttk.Button(box, text="悔棋", command=self.undo).pack(fill="x")
        ttk.Button(box, text="重新开始", command=self.new_game).pack(fill="x",
                                                                 pady=(4, 0))

        ttk.Separator(side).pack(fill="x", pady=8)
        ttk.Label(side, textvariable=self.status_var, wraplength=230,
                  justify="left").pack(anchor="w")

    def pick_file(self, var):
        path = filedialog.askopenfilename(
            title="选择 AI 文件", filetypes=[("Python 文件", "*.py"), ("全部", "*.*")])
        if path:
            var.set(path)

    # ------------------------------------------------------------ 对局管理

    def new_game(self):
        try:
            n = int(self.board_size_var.get())
            k = int(self.win_length_var.get())
            validate_config(n, k)
        except Exception as exc:
            messagebox.showerror("配置错误", str(exc))
            return
        self.board = Board(n, k)
        self.human_color = BLACK if self.human_color_var.get() == "black" else WHITE
        self.busy = False
        self.players = {}
        self._start_players()
        self._resize_canvas()
        self.redraw()
        self.status_var.set(f"{n}x{n}，K={k}，模式：{self._mode_text()}。"
                            f"{'黑棋先行。' if not self.board.is_over() else ''}")
        self._maybe_ai_turn()

    def _mode_text(self):
        return {"pvp": "人人对战", "pve": "人机对战", "eve": "机机对战"}[self.mode_var.get()]

    def _start_players(self):
        """按当前模式创建 AI 实例（人人模式不需要）。"""
        mode = self.mode_var.get()
        n, k = self.board.board_size, self.board.win_length
        limit = float(self.time_limit.get())
        self.players = {}
        if mode == "pvp":
            return
        try:
            cls, name, _ = load_ai(self.ai_path.get())
        except Exception as exc:
            messagebox.showerror("加载 AI 失败", str(exc))
            return
        if mode == "pve":
            ai_color = other_player(self.human_color)
            self.players[ai_color] = AIPlayer(cls, name, ai_color, n, k, limit)
        else:
            try:
                cls2, name2, _ = load_ai(self.ai2_path.get())
            except Exception as exc:
                messagebox.showerror("加载第二个 AI 失败", str(exc))
                return
            self.players[BLACK] = AIPlayer(cls, name, BLACK, n, k, limit)
            self.players[WHITE] = AIPlayer(cls2, name2, WHITE, n, k, limit)
        for p in self.players.values():
            if p.error:
                messagebox.showerror("AI 初始化失败", p.error)

    def _resize_canvas(self):
        n = self.board.board_size
        size = self.margin * 2 + self.cell * (n - 1)
        self.canvas.config(width=size, height=size)

    # ------------------------------------------------------------ 绘制

    def _xy(self, row, col):
        return (self.margin + col * self.cell, self.margin + row * self.cell)

    def redraw(self):
        c = self.canvas
        c.delete("all")
        n = self.board.board_size
        size = self.margin * 2 + self.cell * (n - 1)
        for i in range(n):
            x0, y0 = self.margin, self.margin + i * self.cell
            x1, y1 = size - self.margin, y0
            c.create_line(x0, y0, x1, y1, fill=COLOR_LINE, width=1)
            c.create_line(y0, x0, y1, x1, fill=COLOR_LINE, width=1)
        # 星位（仅 15x15 及以上）
        if n >= 13:
            stars = [(3, 3), (3, n - 4), (n - 4, 3), (n - 4, n - 4)]
            mid = n // 2
            stars.append((mid, mid))
            for r, cc in stars:
                x, y = self._xy(r, cc)
                c.create_oval(x - 3, y - 3, x + 3, y + 3,
                              fill=COLOR_LINE, outline="")
        # 棋子
        radius = self.cell * 0.42
        for r in range(n):
            for cc in range(n):
                v = self.board.grid[r][cc]
                if v == EMPTY:
                    continue
                x, y = self._xy(r, cc)
                c.create_oval(x - radius, y - radius, x + radius, y + radius,
                              fill=COLOR_BLACK if v == BLACK else COLOR_WHITE,
                              outline="#333333", width=1)
        # 最后一手
        if self.board.last_move:
            r, cc = self.board.last_move
            x, y = self._xy(r, cc)
            c.create_oval(x - 4, y - 4, x + 4, y + 4,
                          outline=COLOR_LAST, width=2)
        # 获胜连线
        if self.board.win_line:
            for r, cc in self.board.win_line:
                x, y = self._xy(r, cc)
                c.create_oval(x - radius - 3, y - radius - 3,
                              x + radius + 3, y + radius + 3,
                              outline=COLOR_WIN, width=2)

    # ------------------------------------------------------------ 交互

    def _human_to_move(self):
        return (self.mode_var.get() in ("pvp", "pve")
                and self.board.current == self.human_color
                and not self.board.is_over())

    def on_click(self, event):
        if self.busy or self.board.is_over():
            return
        if self.mode_var.get() == "eve":
            return
        if self.mode_var.get() == "pve" and not self._human_to_move():
            return
        col = round((event.x - self.margin) / self.cell)
        row = round((event.y - self.margin) / self.cell)
        if not self.board.in_bounds(row, col):
            return
        if not self.board.is_legal(row, col):
            return
        self.board.place(row, col)
        self.redraw()
        self._check_over()
        self._maybe_ai_turn()

    def undo(self):
        if self.busy or not self.board.moves:
            return
        self.board.undo()
        # 人机模式下把 AI 的一手也撤掉，保证轮到人类
        if self.mode_var.get() == "pve" and self.board.current != self.human_color:
            self.board.undo()
        self.redraw()
        self.status_var.set("已悔棋。")

    def _check_over(self):
        winner, reason = self.board.result()
        if reason == "playing":
            return False
        if winner:
            name = PLAYER_NAME[winner]
            if self.mode_var.get() == "pve":
                name += "（你赢了！）" if winner == self.human_color else "（AI 获胜）"
            self.status_var.set(f"{name} 获胜（{reason}），共 {self.board.move_count} 手。")
        else:
            self.status_var.set(f"和棋（棋盘下满），共 {self.board.move_count} 手。")
        return True

    # ------------------------------------------------------------ AI 调度

    def _maybe_ai_turn(self):
        if self.board.is_over() or self.busy:
            return
        mode = self.mode_var.get()
        if mode == "pvp":
            self.status_var.set(f"轮到 {PLAYER_NAME[self.board.current]}。")
            return
        color = self.board.current
        if mode == "pve" and color == self.human_color:
            self.status_var.set(f"轮到你（{PLAYER_NAME[color]}）。")
            return
        player = self.players.get(color)
        if player is None:
            return
        self.busy = True
        self.status_var.set(f"{player.name} 思考中…")
        self.root.after(60, self._poll_ai)
        threading.Thread(target=self._ai_worker, args=(player, color),
                         daemon=True).start()

    def _ai_worker(self, player, color):
        move, elapsed, error = player.move(self.board.grid, self.board.last_move)
        self.ai_queue.put((player, color, move, elapsed, error))

    def _poll_ai(self):
        try:
            player, color, move, elapsed, error = self.ai_queue.get_nowait()
        except queue.Empty:
            self.root.after(60, self._poll_ai)
            return
        self.busy = False
        if error:
            loser = color
            winner = other_player(loser)
            self.status_var.set(f"{player.name} 违规（{error}），{PLAYER_NAME[winner]} 获胜。")
            messagebox.showwarning("AI 违规", f"{player.name}：{error}\n按裁判规则判负。")
            return
        row, col = move
        if not self.board.is_legal(row, col):
            self.status_var.set(f"{player.name} 非法落子 ({row},{col})，判负。")
            return
        self.board.place(row, col)
        self.redraw()
        self.status_var.set(f"{player.name} -> ({row}, {col})，用时 {elapsed:.2f}s")
        if self._check_over():
            return
        self._maybe_ai_turn()


def run(board_size=15, win_length=5, ai_path=None, ai2_path=None,
        time_limit=5.0, mode="pve"):
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    GomokuGUI(root, board_size, win_length, ai_path, ai2_path, time_limit, mode)
    root.mainloop()
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="广义五子棋图形界面")
    parser.add_argument("--board", type=int, default=15)
    parser.add_argument("--win", type=int, default=5)
    parser.add_argument("--ai", default=str(HERE / "gomoku_ai.py"))
    parser.add_argument("--ai2", default=str(HERE / "random_ai.py"))
    parser.add_argument("--time", type=float, default=5.0)
    parser.add_argument("--mode", choices=("pvp", "pve", "eve"), default="pve")
    args = parser.parse_args()
    run(args.board, args.win, args.ai, args.ai2, args.time, args.mode)
