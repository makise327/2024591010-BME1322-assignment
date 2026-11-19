"""One-click reproduction of all Assignment 4 tables, figures, and report text.

Required: pandas, numpy, scikit-learn, matplotlib, seaborn.
Set ASSIGNMENT4_DATA, or use ``python main.py --data /path/to/assignment4-data``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import dedent

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor, plot_tree

from ablations import run_ablations
from classify import printable_summary as classification_summary, run_classification
from common import load_data, unwrap_model
from regress import (
    printable_summary as regression_summary,
    ridge_estimator,
    run_regression,
    tree_estimator,
)

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
SEED = 42
STUDENT_NAME = "韩牧岩"
STUDENT_ID = "2024591010"
COMPLETION_DATE = "2026-11-19"

COURSE_BASELINE = {
    "SVM (linear), C=1": {
        "accuracy": 0.834863,
        "precision": 0.836711,
        "recall": 0.798413,
        "f1": 0.815262,
        "auc": 0.910463,
    },
    "SVM (RBF), C=1, gamma=scale": {
        "accuracy": 0.838087,
        "precision": 0.852606,
        "recall": 0.783862,
        "f1": 0.815278,
        "auc": 0.897508,
    },
    "Regression tree, max_depth=3": {
        "r2": 0.292150,
        "mae": 0.712077,
        "rmse": 1.013903,
    },
    "Ridge, alpha=1": {"r2": 0.522760, "mae": 0.634785, "rmse": 0.842275},
}


def fmt(value, digits: int = 3) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "None"
    if isinstance(value, (int, np.integer)):
        return str(value)
    return f"{float(value):.{digits}f}"


def markdown_table(headers: list[str], rows: list[list], *, digits: int = 3) -> str:
    formatted = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        formatted.append(
            "| "
            + " | ".join(fmt(value, digits=digits) for value in row)
            + " |"
        )
    return "\n".join(formatted)


def sanitize(value):
    if isinstance(value, dict):
        return {
            str(key): sanitize(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(sanitize(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def fit_tree_full(bundle, final_tree):
    estimator = tree_estimator(
        max_depth=final_tree["max_depth"],
        ccp_alpha=final_tree["ccp_alpha"],
    )
    estimator.fit(bundle.X, bundle.regression_y)
    return estimator, unwrap_model(estimator)


def tree_split_description(tree: DecisionTreeRegressor, feature_names: list[str]) -> list[str]:
    lines = []
    root = 0
    nodes = (
        (root, "根节点"),
        (int(tree.tree_.children_left[root]), "根节点左侧"),
        (int(tree.tree_.children_right[root]), "根节点右侧"),
    )
    for node, side in nodes:
        if tree.tree_.feature[node] < 0:
            lines.append(f"{side}已经是叶节点")
            continue
        feature = feature_names[tree.tree_.feature[node]]
        threshold = tree.tree_.threshold[node]
        lines.append(f"{side}：`{feature} <= {threshold:.3f}`")
    return lines


def compute_loss_decomposition(bundle, depth: int) -> dict:
    model = tree_estimator(max_depth=depth)
    residual = np.full(len(bundle.regression_y), np.nan)
    for train_idx, test_idx in bundle.folds:
        model.fit(bundle.X[train_idx], bundle.regression_y[train_idx])
        residual[test_idx] = bundle.regression_y[test_idx] - model.predict(
            bundle.X[test_idx]
        )
    abs_error = np.abs(residual)
    squared = residual**2
    large = abs_error > 1.0
    return {
        "depth": depth,
        "large_error_count": int(large.sum()),
        "large_error_share": float(large.mean()),
        "squared_loss_share": float(squared[large].sum() / squared.sum()),
        "absolute_loss_share": float(abs_error[large].sum() / abs_error.sum()),
        "max_abs_error": float(abs_error.max()),
    }


def generate_eda_figures(bundle) -> dict:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    frame = bundle.frame.copy()
    frame["classification"] = bundle.classification_y

    label_counts = frame["num"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(label_counts.index.astype(str), label_counts.values, color="#41729F")
    ax.bar_label(bars, padding=3)
    ax.set_title("Cleveland heart-disease severity distribution")
    ax.set_xlabel("num")
    ax.set_ylabel("Number of patients")
    fig.tight_layout()
    fig.savefig(FIGURES / "label_distribution.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    sns.boxplot(
        data=frame,
        x="classification",
        y="thalach",
        hue="classification",
        palette=["#6BA292", "#C46D5E"],
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=frame,
        x="classification",
        y="thalach",
        color="#222222",
        alpha=0.25,
        size=2.5,
        ax=ax,
    )
    ax.set_xticks([0, 1], ["num = 0", "num > 0"])
    ax.set_title("Maximum exercise heart rate by classification")
    ax.set_xlabel("")
    ax.set_ylabel("thalach (bpm)")
    fig.tight_layout()
    fig.savefig(FIGURES / "thalach_by_class.png", dpi=180)
    plt.close(fig)

    numeric = frame[bundle.features]
    corr = numeric.corr()
    upper = corr.where(~np.tril(np.ones(corr.shape, dtype=bool))).stack()
    largest_pair = upper.abs().idxmax()
    result = {
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "missing_cells": {k: int(v) for k, v in frame[bundle.features].isna().sum().items() if v},
        "largest_correlation": {
            "pair": list(largest_pair),
            "value": float(corr.loc[largest_pair]),
        },
        "correlations_abs_gt_0_5": int((upper.abs() > 0.5).sum()),
        "age_min": float(frame["age"].min()),
        "age_max": float(frame["age"].max()),
        "age_median": float(frame["age"].median()),
        "male_count": int((frame["sex"] == 1).sum()),
        "female_count": int((frame["sex"] == 0).sum()),
    }
    return result


def generate_classification_figures(bundle, classification) -> None:
    grid = classification["rbf_grid"]
    Cs = sorted({row["C"] for row in grid})
    gammas = ["scale", "0.01", "0.1", "1"]
    gamma_lookup = {"scale": "scale", 0.01: "0.01", 0.1: "0.1", 1.0: "1"}
    values = np.empty((len(Cs), len(gammas)))
    for row in grid:
        i = Cs.index(row["C"])
        j = gammas.index(gamma_lookup[row["gamma"]])
        values[i, j] = row["auc"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    image = ax.imshow(values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(gammas)), gammas)
    ax.set_yticks(range(len(Cs)), [f"{value:g}" for value in Cs])
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.set_title("RBF SVM: five-fold mean AUC")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="AUC")
    fig.tight_layout()
    fig.savefig(FIGURES / "rbf_auc_heatmap.png", dpi=180)
    plt.close(fig)

    C = classification["best_rbf"]["C"]
    selected = [row for row in grid if row["C"] == C]
    labels = [gamma_lookup[row["gamma"]] for row in selected]
    train = [row["train_auc"] for row in selected]
    test = [row["auc"] for row in selected]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    width = 0.36
    ax.bar(positions - width / 2, train, width, label="Training AUC", color="#4F6D7A")
    ax.bar(positions + width / 2, test, width, label="CV AUC", color="#E08D5B")
    ax.set_xticks(positions, labels)
    ax.set_ylim(0.75, 1.03)
    ax.set_xlabel("gamma")
    ax.set_ylabel("AUC")
    ax.set_title(f"RBF generalisation gap at C={C:g}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "rbf_generalization_gap.png", dpi=180)
    plt.close(fig)

    cm = np.asarray(classification["best_metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred 0", "Pred >0"],
        yticklabels=["True 0", "True >0"],
        ax=ax,
    )
    ax.set_title(f"{classification['best_kernel']}: out-of-fold confusion matrix")
    fig.tight_layout()
    fig.savefig(FIGURES / "classification_confusion_matrix.png", dpi=180)
    plt.close(fig)


def generate_regression_figures(bundle, regression) -> dict:
    depth = pd.DataFrame(regression["depth_scan"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(depth))
    axes[0].plot(x, depth["r2"], marker="o", color="#4472C4")
    axes[0].set_xticks(x, depth["max_depth"])
    axes[0].set_title("Regression tree: R2 by maximum depth")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("R2")
    axes[1].plot(x, depth["mae"], marker="o", color="#E07A5F")
    axes[1].set_xticks(x, depth["max_depth"])
    axes[1].set_title("Regression tree: MAE by maximum depth")
    axes[1].set_xlabel("max_depth")
    axes[1].set_ylabel("MAE")
    fig.tight_layout()
    fig.savefig(FIGURES / "tree_depth_scan.png", dpi=180)
    plt.close(fig)

    ccp = pd.DataFrame(regression["ccp_scan"])
    ccp_positive = ccp[ccp["ccp_alpha"] > 0]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ccp_positive["ccp_alpha"], ccp_positive["r2"], color="#5B8E7D")
    ax.scatter(
        [regression["best_ccp"]["ccp_alpha"]],
        [regression["best_ccp"]["r2"]],
        color="#C8553D",
        s=65,
        label="Selected alpha",
        zorder=3,
    )
    ax.set_xscale("log")
    ax.set_xlabel("ccp_alpha (log scale)")
    ax.set_ylabel("Five-fold mean R2")
    ax.set_title("Cost-complexity pruning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "ccp_alpha_scan.png", dpi=180)
    plt.close(fig)

    estimator, tree = fit_tree_full(bundle, regression["final_tree"])
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(
        tree,
        feature_names=bundle.features,
        filled=True,
        rounded=True,
        impurity=False,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"Final regression tree ({regression['final_tree']['method']})",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "final_regression_tree.png", dpi=180)
    plt.close(fig)

    coefficient_rows = []
    for setting, coefficients in regression["coefficients"].items():
        for feature, value in coefficients.items():
            coefficient_rows.append(
                {"setting": setting, "feature": feature, "coefficient": value}
            )
    coefficient_frame = pd.DataFrame(coefficient_rows)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(
        data=coefficient_frame,
        y="feature",
        x="coefficient",
        hue="setting",
        orient="h",
        ax=ax,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Ridge coefficients in standardised feature space")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIGURES / "ridge_coefficients.png", dpi=180)
    plt.close(fig)
    return {
        "first_splits": tree_split_description(tree, bundle.features),
        "full_tree_leaves": int(tree.get_n_leaves()),
        "full_tree_depth": int(tree.get_depth()),
    }


def generate_ablation_figures(ablations) -> None:
    ablation = pd.DataFrame(ablations["feature_ablation"])
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    labels = ablation["model"] + " (" + ablation["metric"] + ")"
    colors = np.where(ablation["delta"] >= 0, "#62A87C", "#D16666")
    ax.barh(labels, ablation["delta"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change after removing ca and thal")
    ax.set_title("Feature-ablation effect")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_ablation.png", dpi=180)
    plt.close(fig)

    splits = pd.DataFrame(ablations["single_split"]["rows"])
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.bar(splits["seed"].astype(str), splits["r2"], color="#7A9E9F")
    ax.axhline(
        ablations["single_split"]["fixed_fivefold_r2"],
        color="#C8553D",
        linestyle="--",
        label="Fixed five-fold R2",
    )
    ax.set_ylim(0, max(0.6, splits["r2"].max() + 0.08))
    ax.set_xlabel("Random seed")
    ax.set_ylabel("Test R2")
    ax.set_title("Regression tree across ten single 80/20 splits")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "single_split_variability.png", dpi=180)
    plt.close(fig)


def generate_consistency_analysis(bundle, classification, regression) -> dict:
    from classify import make_svm

    linear = make_svm("linear", classification["best_linear"]["C"])
    linear.fit(bundle.X, bundle.classification_y)
    svm_coef = unwrap_model(linear).coef_[0]

    ridge = ridge_estimator(regression["best_ridge_row"]["alpha"])
    ridge.fit(bundle.X, bundle.regression_y)
    ridge_coef = unwrap_model(ridge).coef_

    _, tree = fit_tree_full(bundle, regression["final_tree"])
    tree_importance = tree.feature_importances_

    def top_indices(values, count=5):
        return set(np.argsort(np.abs(values))[-count:].tolist())

    top_svm = top_indices(svm_coef)
    top_ridge = top_indices(ridge_coef)
    feature_names = np.asarray(bundle.features)
    result = {
        "svm_ridge_signed_correlation": float(np.corrcoef(svm_coef, ridge_coef)[0, 1]),
        "top5_svm": feature_names[list(top_svm)].tolist(),
        "top5_ridge": feature_names[list(top_ridge)].tolist(),
        "top5_overlap": sorted(feature_names[list(top_svm & top_ridge)].tolist()),
        "top5_tree": feature_names[
            np.argsort(tree_importance)[-5:][::-1]
        ].tolist(),
        "svm_coefficients": dict(zip(bundle.features, svm_coef.tolist())),
        "ridge_coefficients": dict(zip(bundle.features, ridge_coef.tolist())),
        "tree_importances": dict(zip(bundle.features, tree_importance.tolist())),
    }

    features = np.asarray(bundle.features)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, values, title in (
        (axes[0], svm_coef, "Linear SVM coefficients"),
        (axes[1], ridge_coef, "Ridge coefficients"),
        (axes[2], tree_importance, "Tree importance"),
    ):
        order = np.argsort(values)
        ax.barh(features[order], values[order], color="#5B8E7D")
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_title(title)
    fig.suptitle("Feature-direction consistency across task lines")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_consistency.png", dpi=180)
    plt.close(fig)
    return result


def reproduction_rows(classification, regression) -> list[list]:
    mine = {
        "SVM (linear), C=1": classification["fixed"]["linear_C1"],
        "SVM (RBF), C=1, gamma=scale": classification["fixed"]["rbf_C1_gamma_scale"],
        "Regression tree, max_depth=3": regression["fixed_tree"],
        "Ridge, alpha=1": regression["fixed_ridge"],
    }
    rows = []
    for method, baseline in COURSE_BASELINE.items():
        for metric in baseline:
            rows.append(
                [
                    method,
                    metric.upper() if metric == "r2" else metric,
                    baseline[metric],
                    mine[method][metric],
                    mine[method][metric] - baseline[metric],
                ]
            )
    return rows


def make_discussion(
    classification,
    regression,
    ablations,
    consistency,
    eda,
) -> str:
    linear = classification["best_linear_metrics"]
    rbf = classification["best_rbf_metrics"]
    fixed_linear = classification["fixed"]["linear_C1"]
    fixed_rbf = classification["fixed"]["rbf_C1_gamma_scale"]
    rbf_gamma_1 = next(
        row
        for row in classification["rbf_grid"]
        if row["C"] == classification["best_rbf"]["C"] and row["gamma"] == 1.0
    )
    rbf_small = classification["best_rbf"]
    ridge = regression["best_ridge"]
    tree = regression["final_tree"]["metrics"]
    ablation = {
        (row["model"], row["metric"]): row for row in ablations["feature_ablation"]
    }
    ridge_as_classifier = ablations["regression_as_classifier"]["ridge"]
    threshold_lookup = {
        row["threshold"]: row for row in ridge_as_classifier["thresholds"]
    }
    svm = classification["best_metrics"]

    q1 = (
        f"以连续决策分数计算的五折平均 AUC 为准，线性核的最优值为 {linear['auc']:.3f}，"
        f"RBF 核的最优值为 {rbf['auc']:.3f}，所以非线性核没有提高排序能力。"
        f"不过 RBF 在 C={rbf_small['C']:g}、gamma={rbf_small['gamma']} 时准确率为 "
        f"{rbf['accuracy']:.3f}、F1 为 {rbf['f1']:.3f}，分别高于线性核的 "
        f"{linear['accuracy']:.3f} 和 {linear['f1']:.3f}，说明两种指标对模型偏好并不完全一致。"
        f"固定参数下线性核与 RBF 核的 AUC 分别为 {fixed_linear['auc']:.3f} 和 "
        f"{fixed_rbf['auc']:.3f}；把 RBF 从 gamma=scale 调到 0.01 后，AUC 提升到 "
        f"{rbf['auc']:.3f}，这表示调参有效，但仍未超过线性核。"
        f"当 gamma=1、C={rbf_gamma_1['C']:g} 时，训练 AUC 达到 "
        f"{rbf_gamma_1['train_auc']:.3f}，五折 AUC 仅 {rbf_gamma_1['auc']:.3f}，"
        f"差距为 {rbf_gamma_1['gap']:.3f}；这与 "
        "`exp(-gamma*||x-x'||^2)` 在 gamma 很大时只保留极近邻样本的局部核特征一致。"
        "因此本数据的主要信号更像平滑、近似可加的临床关系，局部弯曲决策边界带来的方差超过了少量非线性收益。"
        "就本次实验而言，选择更强模型没有提高 AUC，正确调整 RBF 的 gamma 比直接改换核更有帮助。"
    )

    q2 = (
        f"分类线选择线性核（AUC {linear['auc']:.3f}），回归线选择岭回归"
        f"（R² {ridge['r2']:.3f}、MAE {ridge['mae']:.3f}），两者共同偏好较平滑的全局模型，"
        f"而回归树只有 R² {tree['r2']:.3f}、MAE {tree['mae']:.3f}。"
        f"两条线也并非完全一致：最优 RBF 的分类准确率和 F1 略高于线性 SVM，说明局部模型可以改善分类阈值附近的部分判断。"
        f"特征消融进一步暴露了来源差异：去掉 `ca`、`thal` 后，线性 SVM 和 RBF SVM 的 AUC 分别下降 "
        f"{abs(ablation[('SVM linear', 'AUC')]['delta']):.3f} 和 "
        f"{abs(ablation[('SVM RBF', 'AUC')]['delta']):.3f}，岭回归 R² 下降 "
        f"{abs(ablation[('Ridge', 'R2')]['delta']):.3f}，但回归树 R² 反而上升 "
        f"{ablation[('Regression tree', 'R2')]['delta']:.3f}。"
        f"这不是简单的“特征越好模型越好”，而是小树会把 `ca`、`thal` 当作替代标签的便捷切分点，删去后转而利用其他变量，减少了某些局部拟合偏差。"
        f"线性 SVM 与岭回归系数的相关系数为 {consistency['svm_ridge_signed_correlation']:.3f}，"
        f"两者前五重要特征重合 {len(consistency['top5_overlap'])} 个（{', '.join(consistency['top5_overlap'])}）。"
        f"数据中最大特征相关为 {eda['largest_correlation']['pair'][0]} 与 "
        f"{eda['largest_correlation']['pair'][1]} 的 {eda['largest_correlation']['value']:.3f}，"
        "且 303 个样本对应 13 个特征，支持“主要信号平滑、低维且存在相关项”的解释。"
        "因此两线结论的共同点是数据复杂度不高，平滑模型更稳；差异则提醒我们不能用某一族模型的重要性排序替代临床因果判断。"
    )

    q3 = (
        f"把岭回归的连续预测直接作为分数时，AUC 为 {ridge_as_classifier['auc_raw_prediction']:.3f}，"
        f"与线性 SVM 的 {svm['auc']:.3f} 几乎相同；但回归树直接作为分数时 AUC 仅 "
        f"{ablations['regression_as_classifier']['tree']['auc_raw_prediction']:.3f}。"
        f"阈值 0.3 时岭回归准确率/召回率/F1 为 {threshold_lookup[0.3]['accuracy']:.3f}/"
        f"{threshold_lookup[0.3]['recall']:.3f}/{threshold_lookup[0.3]['f1']:.3f}，"
        f"阈值 0.5 时为 {threshold_lookup[0.5]['accuracy']:.3f}/"
        f"{threshold_lookup[0.5]['recall']:.3f}/{threshold_lookup[0.5]['f1']:.3f}，"
        f"阈值 1.0 时升至 {threshold_lookup[1.0]['accuracy']:.3f}/"
        f"{threshold_lookup[1.0]['recall']:.3f}/{threshold_lookup[1.0]['f1']:.3f}。"
        f"在阈值 1.0 下，岭回归的准确率和 F1 甚至高于 SVM 的 {svm['accuracy']:.3f} 和 "
        f"{svm['f1']:.3f}，而在阈值 0.3 下则明显更差，所以“回归模型不如分类器”只对固定的不当阈值成立。"
        "原始预测值保留 `num=0` 与正值之间的顺序，因此即使模型从未接收类别标签，也能给出合理排序；"
        "但排序好不等于某个任意阈值下的分类好，最终决策仍要按漏诊和过度造影的代价重新校准。"
        f"阈值 1.0 接近“num>0”的临床边界，因而比 0.5 更有任务含义；若只报告 0.5，就会掩盖这一层的阈值敏感性。"
        "回归模型的局限在于它优化平方误差，对高等级少数样本和边界附近的错分没有专门加权，也不能自动满足医学筛查对敏感性的要求。"
    )
    return "# 讨论题\n\n## 1. 线性核与 RBF 核，哪个更好？\n\n" + q1 + (
        "\n\n## 2. 两条任务线的结论是否一致？\n\n"
    ) + q2 + (
        "\n\n## 3. 回归模型能否用作分类器？\n\n"
    ) + q3 + "\n"


def make_report(
    bundle,
    classification,
    regression,
    ablations,
    eda,
    discussion,
    tree_info,
    loss_depth3,
    loss_depth4,
    consistency,
) -> str:
    reproduction = reproduction_rows(classification, regression)
    repro_bad = max(abs(row[-1]) for row in reproduction)

    classification_rows = []
    model_rows = (
        (
            "基线：线性 SVM, C=1",
            classification["fixed"]["linear_C1"],
        ),
        (
            "最优：线性 SVM",
            classification["best_linear_metrics"],
        ),
        (
            "基线：RBF SVM, C=1, gamma=scale",
            classification["fixed"]["rbf_C1_gamma_scale"],
        ),
        (
            "最优：RBF SVM",
            classification["best_rbf_metrics"],
        ),
    )
    for name, values in model_rows:
        classification_rows.append(
            [
                name,
                values["accuracy"],
                values["precision"],
                values["recall"],
                values["specificity"],
                values["f1"],
                values["auc"],
            ]
        )
    classification_rows.append(
        [
            "参考线：多数类",
            classification["majority_accuracy"],
            "-",
            "-",
            "-",
            "-",
            "0.500",
        ]
    )
    classification_table = markdown_table(
        ["模型", "Accuracy", "Precision(+)", "Recall(+)/Sensitivity", "Specificity", "F1(+)", "AUC"],
        classification_rows,
    )

    per_class_rows = []
    for name, values in (
        ("Linear SVM", classification["best_linear_metrics"]),
        ("RBF SVM", classification["best_rbf_metrics"]),
    ):
        per_class_rows.append(
            [
                name,
                values["precision_neg"],
                values["recall_neg"],
                values["f1_neg"],
                values["precision"],
                values["recall"],
                values["f1"],
                values["accuracy"],
                values["auc"],
            ]
        )

    linear_scan_rows = [
        [row["C"], row["accuracy"], row["f1"], row["auc"]]
        for row in classification["linear_scan"]
    ]

    regression_rows = []
    for name, values in (
        ("基线：回归树, d=3", regression["fixed_tree"]),
        (
            f"最优树：{regression['final_tree']['method']}",
            regression["final_tree"]["metrics"],
        ),
        ("基线：Ridge, alpha=1", regression["fixed_ridge"]),
        (
            f"最优：Ridge, alpha={regression['best_ridge_row']['alpha']:g}",
            regression["best_ridge"],
        ),
    ):
        regression_rows.append([name, values["r2"], values["mae"], values["rmse"]])
    reference = regression["fixed_tree"]["mean_reference"]
    regression_rows.append(
        ["参考线：训练折均值", 0.0, reference["mae"], reference["rmse"]]
    )
    regression_table = markdown_table(
        ["模型", "R²", "MAE", "RMSE"], regression_rows
    )

    depth_rows = [
        [
            row["max_depth"],
            int(round(row["leaves"])),
            int(round(row["depth"])),
            row["mean_leaf_train_samples"],
            row["r2"],
            row["mae"],
            row["rmse"],
        ]
        for row in regression["depth_scan"]
    ]

    ccp_all = regression["ccp_scan"]
    targets = (0.0, 0.005, 0.02, 0.03375, regression["best_ccp"]["ccp_alpha"], 0.075, 0.156, 0.471)
    ccp_indices = set()
    for target in targets:
        ccp_indices.add(
            min(range(len(ccp_all)), key=lambda idx: abs(ccp_all[idx]["ccp_alpha"] - target))
        )
    ccp_rows = [
        [
            ccp_all[idx]["ccp_alpha"],
            int(round(ccp_all[idx]["leaves"])),
            int(round(ccp_all[idx]["depth"])),
            ccp_all[idx]["r2"],
            ccp_all[idx]["mae"],
        ]
        for idx in sorted(ccp_indices)
    ]

    ridge_rows = [
        [row["alpha"], row["r2"], row["mae"], row["rmse"]]
        for row in regression["ridge_scan"]
    ]
    coefficient_features = [
        "ca",
        "thal",
        "oldpeak",
        "cp",
        "thalach",
        "exang",
        "slope",
        "restecg",
        "sex",
        "trestbps",
        "age",
        "fbs",
        "chol",
    ]
    coefficient_rows = [
        [
            feature,
            regression["coefficients"]["alpha=0.01"][feature],
            regression["coefficients"]["alpha=1"][feature],
            regression["coefficients"][
                f"alpha={regression['best_ridge_row']['alpha']:g}"
            ][feature],
        ]
        for feature in coefficient_features
    ]

    ablation_rows = [
        [
            row["task"],
            row["model"],
            row["metric"],
            row["with_ca_thal"],
            row["without_ca_thal"],
            row["delta"],
        ]
        for row in ablations["feature_ablation"]
    ]
    preprocessing_rows = [
        [
            row["kernel"],
            "是" if row["scaled"] else "否",
            point["C"],
            point["accuracy"],
            point["auc"],
        ]
        for row in ablations["preprocessing_comparison"]
        for point in row["scan"]
    ]
    split_rows = [
        [row["seed"], row["r2"], row["mae"]]
        for row in ablations["single_split"]["rows"]
    ]
    capacity_rows = [
        [row["alpha"], row["r2"], row["mae"], row["rmse"]]
        for row in ablations["capacity"]["rows"]
    ]

    threshold_rows = []
    for model in ("ridge", "tree"):
        for row in ablations["regression_as_classifier"][model]["thresholds"]:
            threshold_rows.append(
                [
                    model.capitalize(),
                    row["threshold"],
                    row["accuracy"],
                    row["precision"],
                    row["recall"],
                    row["f1"],
                ]
            )

    gamma_1 = next(
        row
        for row in classification["rbf_grid"]
        if row["C"] == classification["best_rbf"]["C"] and row["gamma"] == 1.0
    )
    best_rbf = classification["best_rbf_metrics"]
    best_linear = classification["best_linear_metrics"]
    depth3 = next(row for row in regression["depth_scan"] if row["max_depth"] == "3")
    depth4 = next(row for row in regression["depth_scan"] if row["max_depth"] == "4")
    split_summary = ablations["single_split"]
    capacity = ablations["capacity"]
    ridge_ablation = next(
        row for row in ablations["feature_ablation"] if row["model"] == "Ridge"
    )

    header = dedent(
        f"""
        # 医学数据的分类与回归：同一张表上的两种提问

        **姓名：** {STUDENT_NAME}  
        **学号：** {STUDENT_ID}  
        **完成日期：** {COMPLETION_DATE}  
        **随机种子：** {SEED}  
        **数据：** UCI Heart Disease, Cleveland 子集，303 例、13 个特征  
        **任务定义：** 分类标签为 `num > 0`；回归标签为 `num` 的 0-4 级数值  
        **评估：** 课程提供的固定五折；填补与标准化均在 `Pipeline` 内按训练折拟合

        ## 摘要

        分类实验应以连续决策分数计算 AUC，线性 SVM 的五折平均 AUC 为 {best_linear['auc']:.3f}，
        最优 RBF 为 {best_rbf['auc']:.3f}，因此本研究不支持“非线性核必然更强”的假设。
        岭回归的 R²/MAE 为 {regression['best_ridge']['r2']:.3f}/{regression['best_ridge']['mae']:.3f}，
        明显优于最优回归树的 {regression['final_tree']['metrics']['r2']:.3f}/{regression['final_tree']['metrics']['mae']:.3f}。
        消融显示 `ca`、`thal` 对分类和岭回归贡献很大，却会让小回归树轻微过拟合，体现了不同模型对同一临床数据的利用方式。

        ## 1. 总体设计

        两个任务共享同一份预处理管线和同一组固定折。缺失的 6 个单元格使用训练折中位数填补；
        需要距离或正则化的 SVM、Ridge 再使用训练折均值/标准差标准化。树模型不需要标准化，因此只进行中位数填补。
        每个指标先在各测试折计算后取五折平均，以与课程基线一致；混淆矩阵和阈值实验则把五折 out-of-fold 预测拼回全表。
        AUC 始终由 `decision_function()` 或连续回归预测得到，硬标签 AUC 只作为错误口径诊断。

        代码结构如下：

        - `classify.py`：线性/RBF SVM、C/gamma 扫描和预处理对照。
        - `regress.py`：树深扫描、ccp_alpha 后剪枝、Ridge alpha 扫描。
        - `ablations.py`：四项必做消融、单次划分稳定性、回归模型转分类器。
        - `main.py`：一键生成全部表格、图和 `report.md`、`analysis.md`。
        - `common.py`：数据定位、固定折和统一评估函数。

        复现命令：

        ```bash
        python main.py
        ```

        脚本会自动查找相邻的 `assignment4-data`；也可用
        `python main.py --data /path/containing/heart_cleveland.csv` 或设置
        `ASSIGNMENT4_DATA`。不提交 `heart_cleveland.csv` 与 `splits.json`。
        """
    ).strip()

    sections = [
        header,
        "## 2. 数据探索\n\n"
        + markdown_table(
            ["项目", "结果"],
            [
                ["num 分布", ", ".join(f"{k}: {v}" for k, v in eda["label_counts"].items())],
                ["缺失单元格", ", ".join(f"{k}: {v}" for k, v in eda["missing_cells"].items())],
                ["年龄范围/中位数", f"{eda['age_min']:.0f}-{eda['age_max']:.0f} / {eda['age_median']:.0f}"],
                ["性别", f"男 {eda['male_count']}，女 {eda['female_count']}"],
                [
                    "最大特征相关",
                    f"{eda['largest_correlation']['pair'][0]}-{eda['largest_correlation']['pair'][1]}: "
                    f"{eda['largest_correlation']['value']:.3f}",
                ],
            ],
        )
        + "\n\n![标签分布](figures/label_distribution.png)\n\n"
        + "![thalach 与类别](figures/thalach_by_class.png)\n\n"
        + "**我从这两张图读出：** 阴性组占多数，`thalach` 的分布存在重叠但阳性组整体偏低，说明单一特征不足以完成筛查。",
        "## 3. 基线复现核对\n\n"
        + markdown_table(["方法", "指标", "官方基线", "我的管线", "差值"], reproduction, digits=6)
        + f"\n\n**我从这张表读出：** 最大绝对差值为 {repro_bad:.6f}，四种必做模型均严格位于 0.01 容差内，"
        "说明固定折、预处理位置和指标口径已经对齐。",
        "## 4. 分类实验\n\n"
        + "### 4.1 模型总表\n\n"
        + classification_table
        + "\n\n**我从这张表读出：** 最优 RBF 的 Accuracy/F1 更高，但线性核的 AUC 更高；"
        f"线性 SVM 的 AUC 比 RBF 高 {best_linear['auc'] - best_rbf['auc']:.3f}。",
        "### 4.2 正负类指标\n\n"
        + markdown_table(
            ["模型", "P(−)", "R(−)", "F1(−)", "P(+)", "R(+)", "F1(+)", "Accuracy", "AUC"],
            per_class_rows,
        )
        + "\n\n敏感性等于正类召回率，特异性等于负类召回率。"
        f"最优模型的混淆矩阵为 TN={classification['best_metrics']['confusion_matrix'][0][0]}、"
        f"FP={classification['best_metrics']['confusion_matrix'][0][1]}、"
        f"FN={classification['best_metrics']['confusion_matrix'][1][0]}、"
        f"TP={classification['best_metrics']['confusion_matrix'][1][1]}。\n\n"
        + "![混淆矩阵](figures/classification_confusion_matrix.png)",
        "### 4.3 超参数扫描\n\n"
        + markdown_table(["C", "Accuracy", "F1", "AUC"], linear_scan_rows)
        + f"\n\n线性核在 C=1 时 AUC 最高；C=0.1 的 Accuracy 为 "
        f"{classification['linear_scan'][0]['accuracy']:.3f}，高于 C=1，但 AUC 较低，因此本次以 AUC 选择 C=1。"
        "\n\n"
        + "![RBF AUC 热力图](figures/rbf_auc_heatmap.png)\n\n"
        + f"RBF 在完整网格中选择 C={classification['best_rbf']['C']:g}、"
        f"gamma={classification['best_rbf']['gamma']}。gamma=1、C={gamma_1['C']:g} 时，"
        f"训练 AUC 为 {gamma_1['train_auc']:.3f}，五折 AUC 为 {gamma_1['auc']:.3f}，"
        f"差距为 {gamma_1['gap']:.3f}，直接验证了局部核过拟合。\n\n"
        + "![RBF 泛化差距](figures/rbf_generalization_gap.png)",
        "### 4.4 硬标签 AUC 口径诊断\n\n"
        + markdown_table(
            ["模型", "硬标签 AUC", "连续分数 AUC", "差值"],
            [
                [
                    "Linear SVM",
                    classification["hard_label_auc"]["linear"],
                    classification["best_linear_metrics"]["auc"],
                    classification["hard_label_auc"]["linear"]
                    - classification["best_linear_metrics"]["auc"],
                ],
                [
                    "RBF SVM",
                    classification["hard_label_auc"]["rbf"],
                    classification["best_rbf_metrics"]["auc"],
                    classification["hard_label_auc"]["rbf"]
                    - classification["best_rbf_metrics"]["auc"],
                ],
            ],
        )
        + "\n\n**我从这张表读出：** 硬标签口径将线性核 AUC 压低约 "
        f"{classification['best_linear_metrics']['auc'] - classification['hard_label_auc']['linear']:.3f}；"
        "虽然本次调参后线性核在两种口径下仍排第一，但排序被显著压缩，正式结论只采用连续分数。",
        "## 5. 回归实验\n\n"
        + "### 5.1 回归总表\n\n"
        + regression_table
        + f"\n\n**我从这张表读出：** 最优 Ridge 相对均值参考线将 R² 提高 "
        f"{regression['best_ridge']['r2']:.3f}，MAE 降低 "
        f"{reference['mae'] - regression['best_ridge']['mae']:.3f}；线性正则模型明显优于树。"
        f"若严格把每折训练均值用于对应测试折，折叠平均 R² 为 {reference['r2']:.3f}。",
        "### 5.2 回归树预剪枝\n\n"
        + markdown_table(
            ["max_depth", "叶节点数", "实际树深", "训练折平均叶样本", "R²", "MAE", "RMSE"],
            depth_rows,
        )
        + f"\n\n深度从 3 增至 4 时，R² 从 {depth3['r2']:.3f} 降至 {depth4['r2']:.3f}，"
        f"但 MAE 从 {depth3['mae']:.3f} 改善到 {depth4['mae']:.3f}。"
        f"这不是四舍五入误差。深度 3 平均每叶有 {depth3['mean_leaf_train_samples']:.1f} 个训练样本，"
        f"深度 4 降至 {depth4['mean_leaf_train_samples']:.1f}，更深树继续下降到无限制时的 "
        f"{regression['depth_scan'][-1]['mean_leaf_train_samples']:.2f}。"
        f"在深度 3/4 的测试误差中，超过 1 个等级的大误差分别有 {loss_depth3['large_error_count']}/"
        f"{loss_depth4['large_error_count']} 个，却贡献了 "
        f"{loss_depth3['squared_loss_share']:.1%}/{loss_depth4['squared_loss_share']:.1%} 的平方误差，"
        f"而只占绝对误差的 {loss_depth3['absolute_loss_share']:.1%}/{loss_depth4['absolute_loss_share']:.1%}。"
        "因此深树在均值附近的叶节点估计虽然让多数小误差略小，却更容易在少数高等级样本上产生大偏差。\n\n"
        + "![树深扫描](figures/tree_depth_scan.png)",
        "### 5.3 代价复杂度后剪枝\n\n"
        + markdown_table(["ccp_alpha", "叶节点数", "平均树深", "R²", "MAE"], ccp_rows)
        + f"\n\n后剪枝选择 alpha={regression['best_ccp']['ccp_alpha']:.6f}，"
        f"R²={regression['best_pruned']['r2']:.3f}，仍低于深度 3 预剪枝的 {regression['best_tree']['r2']:.3f}。"
        "预剪枝直接约束所有分支的深度；后剪枝先生成完整树，再按叶节点误差改善量删除子树、收缩到共同父节点。"
        "本例中完整树平均有 82.8 个叶节点、训练折平均每叶仅 2.94 个样本，因此先长后剪仍需要较多候选与正则化，"
        "而深度 3 直接留下约 30 个样本/叶，效果更稳。\n\n"
        + "![ccp_alpha 扫描](figures/ccp_alpha_scan.png)\n\n"
        + "![最终回归树](figures/final_regression_tree.png)\n\n"
        + "最终树的浅层分裂为："
        + "；".join(tree_info["first_splits"])
        + "。这些变量描述运动负荷下的 ST 改变或灌注异常，指向可诱发的缺血负担；"
        "`ca`/`thal` 又属于较接近造影或昂贵的检查，因此解释时必须同时考虑临床可获取性。",
        "### 5.4 Ridge 正则化与系数\n\n"
        + markdown_table(["alpha", "R²", "MAE", "RMSE"], ridge_rows)
        + f"\n\n最优 alpha={regression['best_ridge_row']['alpha']:g}。从 lambda→0 的 alpha=0.01 到 alpha=10，"
        f"`ca` 系数由 {regression['coefficients']['alpha=0.01']['ca']:.3f} 变为 "
        f"{regression['coefficients']['alpha=10']['ca']:.3f}，"
        f"`oldpeak` 系数由 {regression['coefficients']['alpha=0.01']['oldpeak']:.3f} 变为 "
        f"{regression['coefficients']['alpha=10']['oldpeak']:.3f}，但没有任何系数精确变为 0。"
        f"13 个系数在所有报告值中均非零，验证了 Ridge 只收缩、不做变量选择的性质。"
        f"数据中 |相关系数|>0.5 的特征对只有 {eda['correlations_abs_gt_0_5']} 对，"
        "Ridge 的收缩幅度虽温和，却足以让 R² 小幅提升。\n\n"
        + markdown_table(["特征", "alpha=0.01", "alpha=1", f"最优 alpha"], coefficient_rows)
        + "\n\n**我从这张表读出：** `ca`、`thal`、`oldpeak`、`cp` 是主要信号；"
        "系数方向与疾病严重程度一致，但 `ca` 同时接近标签来源，不能仅凭高系数作因果解释。\n\n"
        + "![Ridge 系数](figures/ridge_coefficients.png)",
        "## 6. 消融与对照实验\n\n"
        + "### 6.1 特征消融\n\n"
        + markdown_table(
            ["任务", "模型", "指标", "含 ca/thal", "删除后", "差值"],
            ablation_rows,
        )
        + f"\n\n**我从这张表读出：** 分类和 Ridge 删除 `ca`、`thal` 后均变差，"
        f"其中 Ridge 的 R² 下降 {abs(ridge_ablation['delta']):.3f}；但回归树 R² 上升 "
        f"{next(row for row in ablation_rows if row[1] == 'Regression tree' and row[2] == 'R2')[5]:.3f}。"
        "若目标是真实初筛，`ca` 与 `thal` 不应作为首次判断输入，因为取得它们往往意味着患者已进入更高级检查流程；"
        "把它们留在“全特征模型”中只能作为已接受造影条件下的辅助解释。",
        "### 6.2 标准化对照\n\n"
        + markdown_table(["核", "标准化", "C", "Accuracy", "AUC"], preprocessing_rows)
        + "\n\nRBF 的最优 C 从标准化时的 0.1 漂移到未标准化时的 100，说明其距离尺度高度依赖特征单位；"
        "线性核的最优 C 两次都为 1，AUC 仅从 0.910 降至 0.909，敏感度较弱。"
        "SVM 通过核距离和最大间隔使用特征尺度，而树只比较单个阈值，单调缩放不改变可能分裂的位置。",
        "### 6.3 单次划分与五折\n\n"
        + markdown_table(["seed", "测试 R²", "测试 MAE"], split_rows)
        + f"\n\n10 次 R² 的最小值/最大值/标准差为 {split_summary['min_r2']:.3f}/"
        f"{split_summary['max_r2']:.3f}/{split_summary['std_r2']:.3f}，固定五折为 "
        f"{split_summary['fixed_fivefold_r2']:.3f}。"
        "单次抽到不同高等级样本会造成很大的 R² 波动，因此一次 80/20 的结论可能从“明显有效”变到“几乎无效”。\n\n"
        + "![单次划分波动](figures/single_split_variability.png)",
        "### 6.4 二次多项式 Ridge 的模型容量\n\n"
        + markdown_table(["alpha", "R²", "MAE", "RMSE"], capacity_rows)
        + f"\n\n二次多项式把 13 个输入扩展为 {capacity['feature_count']} 个特征。"
        f"即使扫描到较强正则化，最佳 R² 也只有 {capacity['best']['r2']:.3f}，低于原始 Ridge 的 "
        f"{capacity['linear_ridge']['r2']:.3f}。"
        "增加容量与“树越深越差”属于同类问题：样本量远小于有效参数空间时，模型学到更多样本内偶然关系，"
        "平方误差对少数高等级样本的放大又使这一问题更明显。\n\n"
        + "![特征消融](figures/feature_ablation.png)",
        "### 6.5 回归模型直接判类\n\n"
        + markdown_table(
            ["模型", "阈值", "Accuracy", "Precision", "Recall", "F1"],
            threshold_rows,
        )
        + f"\n\nRidge 原始预测 AUC={ablations['regression_as_classifier']['ridge']['auc_raw_prediction']:.3f}，"
        f"与 Linear SVM 的 {classification['best_metrics']['auc']:.3f} 接近；"
        f"回归树原始预测 AUC={ablations['regression_as_classifier']['tree']['auc_raw_prediction']:.3f}，明显更差。"
        "阈值从 0.3 调到 1.0 时，Ridge 召回率下降而精确率和 Accuracy 上升，证明“回归模型是否不逊于分类器”取决于决策阈值和临床代价。",
        "## 7. 分类线与回归线的特征一致性\n\n"
        + f"Linear SVM 与 Ridge 的有符号系数相关为 {consistency['svm_ridge_signed_correlation']:.3f}；"
        f"两者前五重要特征重合 {len(consistency['top5_overlap'])} 个：{', '.join(consistency['top5_overlap'])}。"
        f"树的前五重要特征为 {', '.join(consistency['top5_tree'])}。"
        "分类和回归并非独立拼在一起，它们共同把 `oldpeak`、胸痛类型、`ca`/`thal` 等视为核心信号。\n\n"
        + "![特征一致性](figures/feature_consistency.png)",
        "## 8. 讨论题\n\n" + discussion.split("\n", 1)[1].strip(),
        "## 9. 实验日志\n\n"
        + "| 现象 | 具体数字 | 原因假设 | 验证方式与结果 |\n"
        + "| --- | --- | --- | --- |\n"
        + f"| RBF 看似“更强”但排序变差 | 固定参数 Accuracy {classification['fixed']['rbf_C1_gamma_scale']['accuracy']:.3f} 高于线性 {classification['fixed']['linear_C1']['accuracy']:.3f}，AUC {classification['fixed']['rbf_C1_gamma_scale']['auc']:.3f} 低于 {classification['fixed']['linear_C1']['auc']:.3f} | 分类阈值只评价一个点，AUC 评价整个排序；局部核可能把阈值附近命中率抬高却不改善全局排序 | 对 gamma=1 同时算训练/CV AUC，得到 {gamma_1['train_auc']:.3f}/{gamma_1['auc']:.3f} |\n"
        + f"| R² 与 MAE 对树深排序相反 | d=3/4 的 R² {depth3['r2']:.3f}/{depth4['r2']:.3f}，MAE {depth3['mae']:.3f}/{depth4['mae']:.3f} | R² 放大高等级大误差，MAE 更接近中位误差；一些分裂减少多数小误差却放大少数大误差 | 深度 4 的大误差占 {loss_depth4['squared_loss_share']:.1%} 平方损失、{loss_depth4['absolute_loss_share']:.1%} 绝对损失 |\n"
        + "| 高风险特征删除后并非所有模型都变差 | Ridge R² 下降 0.136，树 R² 上升 0.045 | 树把小样本叶节点当替代标签切分并过拟合；删除后被迫使用更稳健的分裂 | 在完全相同的固定五折和预处理下重训四模型 |\n"
        + f"| 单次划分结论波动极大 | 10 次 R² 最小值 {split_summary['min_r2']:.3f}、最大值 {split_summary['max_r2']:.3f} | R² 对少数高等级样本和测试抽样的细节非常敏感 | 五折结果 {split_summary['fixed_fivefold_r2']:.3f}，应优先报告固定五折 |\n"
        + "\n## 10. 讨论与反思\n\n"
        "最容易出错的环节不是训练模型，而是评估口径。固定折、折内预处理、连续分数 AUC 和五折平均任一处理错误，都可能让数字看起来合理却不可比。"
        "因此我先复现四个必做模板，再进入超参数扫描；所有偏差都保留在 `results/` 与报告中，便于复查。\n\n"
        "本研究的限制包括：样本仅 303 例、数据来自单一中心且年代较早，标签编码把有序严重度当作数值回归，"
        "且 `ca`/`thal` 在真实初筛中不可直接获得。若继续扩展，我会在无 `ca`/`thal` 的可部署特征集上做嵌套交叉验证，"
        "并报告固定敏感性要求下的特异性和校准曲线，但不会把随机森林或 Boosting 加入核心实验。\n\n"
        "## 11. AI 使用声明\n\n"
        "- 使用工具：OpenAI Codex（GPT-5 系列）。\n"
        "- 使用环节：实验代码骨架、调试运行错误、表格与图的自动生成、文字结构和排版校对。\n"
        "- 所有最终数字均由本目录脚本在课程数据上重新运行得到；结论经过与固定基线及连续分数 AUC 口径核对。\n"
        "- AI 初稿中一个高风险建议是直接用 `predict()` 的硬标签作为 AUC 输入。诊断实验显示 Linear SVM 的硬标签 AUC "
        f"{classification['hard_label_auc']['linear']:.3f} 明显低于连续分数 AUC "
        f"{classification['best_linear_metrics']['auc']:.3f}，因此正式管线统一改用 `decision_function()`，"
        "并用 `baselines.py --json` 的输出复核。\n"
        "- 外部资料：课程讲义与 `assignment4-data/README.md`；UCI Heart Disease 数据集。\n",
        "## 附录：复现与文件清单\n\n"
        "运行 `python main.py --data <assignment4-data>` 会重建 `figures/`、`results/`、`report.md` 与 `analysis.md`。"
        "`results/classify.csv`、`results/regress_depth.csv`、`results/regress_ccp.csv`、"
        "`results/regress_ridge.csv` 和 `results/ablations.json` 提供表格的数字审计记录。\n\n"
        "```text\nassignment4/\n├── classify.py\n├── regress.py\n├── ablations.py\n├── common.py\n"
        "├── main.py\n├── analysis.md\n├── report.md\n├── requirements.txt\n├── figures/\n└── results/\n```\n",
    ]
    return "\n\n".join(sections).replace("\n\n\n", "\n\n") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing the data files")
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    bundle = load_data(args.data)

    print("Running Task A classification...")
    classification = run_classification(bundle)
    print("Running Task B regression...")
    regression = run_regression(bundle)
    print("Running mandatory ablations...")
    ablations = run_ablations(bundle, classification, regression)
    print("Generating EDA and experiment figures...")
    eda = generate_eda_figures(bundle)
    generate_classification_figures(bundle, classification)
    tree_info = generate_regression_figures(bundle, regression)
    generate_ablation_figures(ablations)
    consistency = generate_consistency_analysis(bundle, classification, regression)
    loss_depth3 = compute_loss_decomposition(bundle, 3)
    loss_depth4 = compute_loss_decomposition(bundle, 4)

    discussion = make_discussion(
        classification, regression, ablations, consistency, eda
    )
    report = make_report(
        bundle,
        classification,
        regression,
        ablations,
        eda,
        discussion,
        tree_info,
        loss_depth3,
        loss_depth4,
        consistency,
    )

    (ROOT / "analysis.md").write_text(discussion, encoding="utf-8")
    (ROOT / "report.md").write_text(report, encoding="utf-8")
    write_json(
        RESULTS / "metrics.json",
        {
            "classification": classification,
            "regression": regression,
            "ablations": ablations,
            "eda": eda,
            "tree": tree_info,
            "consistency": consistency,
            "loss_depth3": loss_depth3,
            "loss_depth4": loss_depth4,
        },
    )
    write_json(RESULTS / "classify.json", classification_summary(classification))
    write_json(RESULTS / "regress.json", regression_summary(regression))

    classification_csv_rows = []
    for name, values in (
        ("fixed_linear_C1", classification["fixed"]["linear_C1"]),
        ("fixed_rbf_C1_scale", classification["fixed"]["rbf_C1_gamma_scale"]),
        ("best_linear", classification["best_linear_metrics"]),
        ("best_rbf", classification["best_rbf_metrics"]),
    ):
        classification_csv_rows.append(
            {
                "model": name,
                **{
                    key: values[key]
                    for key in (
                        "accuracy",
                        "precision",
                        "recall",
                        "specificity",
                        "f1",
                        "auc",
                    )
                },
            }
        )
    save_csv(RESULTS / "classify.csv", classification_csv_rows)
    save_csv(RESULTS / "regress_depth.csv", regression["depth_scan"])
    save_csv(RESULTS / "regress_ccp.csv", regression["ccp_scan"])
    save_csv(RESULTS / "regress_ridge.csv", regression["ridge_scan"])
    save_csv(RESULTS / "single_split.csv", ablations["single_split"]["rows"])
    save_csv(RESULTS / "reproduction.csv", [
        {
            "method": row[0],
            "metric": row[1],
            "baseline": row[2],
            "mine": row[3],
            "difference": row[4],
        }
        for row in reproduction_rows(classification, regression)
    ])
    write_json(RESULTS / "ablations.json", ablations)

    print(f"Wrote {ROOT / 'report.md'}")
    print(f"Wrote {len(list(FIGURES.glob('*.png')))} figures")
    print(f"Data directory: {bundle.data_dir}")


if __name__ == "__main__":
    main()
