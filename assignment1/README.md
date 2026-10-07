# Assignment 1 —— 广义五子棋与对抗搜索

**姓名**：韩牧岩　**学号**：2024591010　**课程**：BME1322　**完成日期**：2026-10-07

统一协议 AI + 支持三种模式的游戏程序 + 实验报告。
完整的设计说明、算法伪代码与全部实验数据见 **[report.md](report.md)**。

## 目录内容

| 文件 | 说明 |
| --- | --- |
| `gomoku_ai.py` | **评赛用 AI**（统一协议 v1）。迭代加深 + Negamax + Alpha-Beta 剪枝 + Zobrist 置换表 + 增量式棋型评估 |
| `gomoku_game.py` | 棋局逻辑：落子、悔棋、K 连判胜（含长连）、和棋判定 |
| `main.py` | 统一入口（默认图形界面，无图形环境自动回退命令行） |
| `main_cli.py` | 命令行界面：人人 / 人机 / 机机三种模式 |
| `gui.py` | Tkinter 图形界面（仅标准库），AI 后台线程思考 |
| `ai_loader.py` | 按统一协议加载任意 AI 文件，含计时与合法性校验 |
| `random_ai.py` | 课程提供的随机 AI 参考实现（原样保留，用于自测与基线） |
| `experiments.py` | 报告中的对比实验脚本（自带计时与搜索深度统计） |
| `report.md` | 实验报告 |
| `requirements.txt` | 依赖说明（核心代码零第三方依赖） |

## 运行方式

```bash
python main.py                                              # 图形界面（人机对战）
python main_cli.py --mode pvp --board 15 --win 5            # 命令行：人人对战
python main_cli.py --mode pve --player black --time 5       # 命令行：人机对战
python main_cli.py --mode eve --board 9 --win 4 --games 4   # 命令行：机机对战

# 课程裁判程序
python arena.py gomoku_ai.py random_ai.py --board 15 --win 5
python arena.py gomoku_ai.py random_ai.py --board 9 --win 4 --time 1.0 --games 1

# 复现报告中的实验
python experiments.py all
```

棋盘的 `N` 与连珠数 `K` 全部来自构造参数 / 命令行参数 / 界面设置，
代码中没有写死任何尺寸或"五连"，可自适应任意合法 `(N, K)` 组合。

## 主要结果

| 实验 | 结果 |
| --- | --- |
| 对 `random_ai`（15x15, K=5, 1.0s，20 局） | **20 胜 0 负**，平均每步 0.417s，平均搜索深度 3.6 层 |
| 对 `random_ai`（默认 5.0s，4 局） | 4 胜 0 负，平均每步 1.906s，平均搜索深度 4.5 层 |
| 自我对战（6 个固定开局，0.5s） | 先手 5:1 后手，平均对局长度 30.2 手 |
| 四组 (N, K) 配置（各 10 局） | 15x15/K=5、9x9/K=4、9x9/K=5、13x13/K=6 **全部 100% 胜率** |
| 迭代加深 vs 固定深度 2（配对比较） | **8:2** |
| 课程裁判 `arena.py` 合规验证 | 15x15/K=5/5.0s、9x9/K=4/1.0s 均无超时、无非法落子；100+ 手长局亦无超时 |

## 协议合规说明

* `GomokuAI(player_id, board_size, win_length)` + `get_move(board, last_opponent_move, time_limit)`；
* 只读取传入棋盘的副本，不依赖修改裁判数据；
* 思考时间取 `time_limit` 的 70%，节点级时间检查 + 只接受完整搜索结果，确保不超时；
* 根节点先处理"一步取胜 / 一步被封杀"，关键战术不会被时间切断；
* 任何异常路径都有兜底，始终返回合法着法。
