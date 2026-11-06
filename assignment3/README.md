# BME1322 Assignment 3 —— 血糖调控智能体

**姓名**：韩牧岩　**学号**：2024591010　**课程**：BME1322　**完成日期**：2026-11-06

本作业在同一份随机策略交互数据上比较“先学习模型再规划”和“直接进行
表格 Q-Learning”两条路线。完整设计、实验数据、图表和分析见
**[report.md](report.md)**，两道简答题见 **[analysis.md](analysis.md)**。

## 目录内容

| 文件 | 说明 |
| --- | --- |
| `model_based.py` | 计数法估计转移与奖励，并通过同步价值迭代提取策略 |
| `q_learning.py` | 离线表格 Q-Learning，按给定 transition 顺序更新 |
| `main.py` | 数据生成、消融、在线探索、评估及全部图表生成入口 |
| `report.md` | 完整实验报告 |
| `analysis.md` | 稀疏访问敏感性与子样本策略差异简答 |
| `requirements.txt` | 实验依赖 |
| `figures/` | 报告引用的 7 张实验图 |

## 主要结果

| 方法 | 平均无折扣回报 | B3 时间比例 | B1 终止率 |
| --- | ---: | ---: | ---: |
| 基于模型的学习 | 88.3588 | 63.8016% | 2.2000% |
| Q-Learning | **90.2858** | **63.8539%** | **0.4000%** |

两条路线在 B2–B9 上的贪心策略一致率为 **8/8（100%）**。在线附加实验中，
衰减 ε 的最终 50 步平均回报为 **32.4062**，固定 ε 为 **-12.6896**。

## 运行方式

课程提供的 `glucose_env.py` 与 `sanity_check.py` 位于本目录上一级。请从
`assignment3/` 的上一级目录运行：

```bash
pip install -r assignment3/requirements.txt
python assignment3/main.py
python sanity_check.py
```

`main.py` 使用固定随机种子重新生成实验数据、评估策略并更新 `figures/`。
提交目录不包含课程提供的两个文件、原始数据或 Python 缓存。
