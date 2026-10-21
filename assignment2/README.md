# BME1322 Assignment 2 —— 手写数字分类

**姓名**：韩牧岩　**学号**：2024591010　**课程**：BME1322　**完成日期**：2026-10-21

从零实现的 Bernoulli Naive Bayes 与小型手工贝叶斯网络，在完整 MNIST 测试集上完成
0-9 十分类实验。完整算法说明、网络结构、实验分析和误差分析见
**[report.md](report.md)**，排版后的报告见 **[report.pdf](report.pdf)**。

## 目录内容

| 文件 | 说明 |
| --- | --- |
| `naive_bayes.py` | Naive Bayes Protocol v1 模型，784 维二值像素及 Laplace smoothing |
| `bayes_net.py` | 12 个离散区域特征、手工 DAG、CPT 学习及 BayesNet Protocol v1 模型 |
| `main.py` | MNIST 读取、训练、完整测试集评估与全部图表生成入口 |
| `results.json` | 完整测试集的总体指标、逐类指标、混淆矩阵及运行时间 |
| `report.md` | Markdown 实验报告 |
| `report.pdf` | 已检查排版的 8 页报告 |
| `figures/` | 网络结构图、混淆矩阵和误分类样例 |

## 主要结果

| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes | **0.8458** | 0.8471 | 0.8431 | **0.8439** |
| Small Bayesian Network | **0.6865** | 0.6871 | 0.6813 | **0.6798** |

## 运行方式

```bash
pip install -r requirements.txt
python main.py --data-dir /path/to/assignment2-data/mnist
```

`main.py` 会重新训练两个模型、评估全部 10,000 张测试图，并更新 `results.json`
和 `figures/` 中的图表。

## 协议与合规说明

- `NaiveBayesClassifier(alpha=1.0)` 与 `BayesNetClassifier(alpha=1.0)` 均实现
  `fit(X, y)`、`predict(X)` 接口；
- `bayes_net.py` 提供可独立调用的 `extract_features(X)`；
- 两个模型均由 NumPy 从零实现，没有调用 `sklearn.naive_bayes`、`pgmpy`、
  `bnlearn` 或其他现成概率模型；
- 贝叶斯网络包含 1 个类别根节点、12 个特征节点和 20 条有向边，没有隐藏变量、
  自动结构学习或复杂近似推理；
- 原始 MNIST 数据不包含在仓库中。
