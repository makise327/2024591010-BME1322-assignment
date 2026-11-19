# BME1322 Assignment 4 —— 医学数据的分类与回归

**姓名**：韩牧岩　**学号**：2024591010　**课程**：BME1322　**完成日期**：2026-11-19

本作业在 UCI Cleveland Heart Disease 数据上完成两条任务线：以 `num > 0`
预测显著冠脉狭窄，并以 `num` 的 0-4 级预测狭窄严重程度。完整实验设计、
基线复现、超参数扫描、消融实验、图表和讨论见 **[report.md](report.md)**，
三道讨论题见 **[analysis.md](analysis.md)**。

## 目录内容

| 文件 | 说明 |
| --- | --- |
| `classify.py` | 线性/RBF SVM、C/gamma 扫描和预处理对照 |
| `regress.py` | 回归树深度扫描、ccp_alpha 后剪枝和 Ridge alpha 扫描 |
| `ablations.py` | 四项必做消融、单次划分稳定性和回归模型转分类器 |
| `common.py` | 数据定位、固定五折与统一评估函数 |
| `main.py` | 一键生成报告、图表和全部审计结果 |
| `report.md` | 完整实验报告 |
| `analysis.md` | 三道讨论题简答 |
| `figures/` | 报告引用的 12 张图 |
| `results/` | 指标明细与复现审计文件 |

## 主要结果

| 任务 | 模型 | 主要指标 |
| --- | --- | --- |
| 分类 | 线性 SVM | Accuracy 0.835，AUC **0.910** |
| 分类 | 最优 RBF SVM | Accuracy **0.848**，AUC 0.909 |
| 回归 | 最优 Ridge | R² **0.524**，MAE **0.634** |
| 回归 | 深度 3 回归树 | R² 0.292，MAE 0.712 |

四个必做模型在自建管线上与课程基线逐项一致，最大绝对差值为 0。
当 RBF 的 `gamma=1` 时，训练 AUC 达到 1.000，而固定五折 AUC 降至
0.804，直接展示了局部核过拟合。

## 运行方式

课程提供的 `heart_cleveland.csv` 与 `splits.json` 不包含在提交目录中。
请将 `assignment4-data/` 放在本目录上一级，或显式指定数据目录：

```bash
pip install -r requirements.txt
python main.py
python main.py --data /path/to/assignment4-data
```

`main.py` 会重建设计报告、12 张图和 `results/` 中的审计文件。
