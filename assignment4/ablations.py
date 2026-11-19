"""Mandatory ablations and robustness checks for Assignment 4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from classify import make_svm, run_classification
from common import load_data, make_pipeline, rounded_dict
from regress import ridge_estimator, run_regression, tree_estimator

SPLIT_SEEDS = tuple(range(100, 110))
POLY_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
THRESHOLDS = (0.3, 0.5, 0.7, 1.0)


def _selected_classifiers(bundle, classification_summary):
    linear = classification_summary["best_linear"]
    rbf = classification_summary["best_rbf"]
    return {
        "SVM linear": make_svm("linear", linear["C"]),
        "SVM RBF": make_svm("rbf", rbf["C"], rbf["gamma"]),
    }


def _tree_from_summary(final_tree):
    return tree_estimator(
        max_depth=final_tree["max_depth"],
        ccp_alpha=final_tree["ccp_alpha"],
    )


def feature_ablation(bundle, classification_summary, regression_summary) -> list[dict]:
    keep_names = [name for name in bundle.features if name not in {"ca", "thal"}]
    keep_idx = [bundle.features.index(name) for name in keep_names]
    X_reduced = bundle.X[:, keep_idx]
    rows = []

    for name, estimator in _selected_classifiers(
        bundle, classification_summary
    ).items():
        from common import evaluate_classifier

        full_metrics = evaluate_classifier(
            estimator,
            bundle.X,
            bundle.classification_y,
            bundle.folds,
        )
        reduced_metrics = evaluate_classifier(
            estimator,
            X_reduced,
            bundle.classification_y,
            bundle.folds,
        )
        rows.append(
            {
                "task": "classification",
                "model": name,
                "metric": "AUC",
                "with_ca_thal": full_metrics["auc"],
                "without_ca_thal": reduced_metrics["auc"],
                "delta": reduced_metrics["auc"] - full_metrics["auc"],
            }
        )

    for name, estimator in (
        ("Regression tree", _tree_from_summary(regression_summary["final_tree"])),
        ("Ridge", ridge_estimator(regression_summary["best_ridge_row"]["alpha"])),
    ):
        from common import evaluate_regressor

        full_metrics = evaluate_regressor(
            estimator,
            bundle.X,
            bundle.regression_y,
            bundle.folds,
        )
        reduced_metrics = evaluate_regressor(
            estimator,
            X_reduced,
            bundle.regression_y,
            bundle.folds,
        )
        for metric in ("r2", "mae"):
            rows.append(
                {
                    "task": "regression",
                    "model": name,
                    "metric": metric.upper() if metric == "r2" else "MAE",
                    "with_ca_thal": full_metrics[metric],
                    "without_ca_thal": reduced_metrics[metric],
                    "delta": reduced_metrics[metric] - full_metrics[metric],
                }
            )
    return rows


def single_split_comparison(bundle, regression_summary) -> dict:
    estimator = _tree_from_summary(regression_summary["final_tree"])
    results = []
    for seed in SPLIT_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            bundle.X,
            bundle.regression_y,
            test_size=0.20,
            random_state=seed,
            shuffle=True,
        )
        estimator.fit(X_train, y_train)
        prediction = estimator.predict(X_test)
        results.append(
            {
                "seed": seed,
                "r2": float(r2_score(y_test, prediction)),
                "mae": float(mean_absolute_error(y_test, prediction)),
            }
        )
    r2_values = np.asarray([row["r2"] for row in results], dtype=float)
    return {
        "rows": results,
        "min_r2": float(r2_values.min()),
        "max_r2": float(r2_values.max()),
        "std_r2": float(r2_values.std(ddof=0)),
        "mean_r2": float(r2_values.mean()),
        "fixed_fivefold_r2": regression_summary["final_tree"]["metrics"]["r2"],
        "tree_model": regression_summary["final_tree"]["method"],
    }


def poly_pipeline(alpha: float, degree: int = 2) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "polynomial",
                PolynomialFeatures(degree=degree, include_bias=False),
            ),
            ("poly_scale", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def capacity_comparison(bundle, regression_summary) -> dict:
    from common import evaluate_regressor

    rows = []
    for alpha in POLY_ALPHAS:
        metrics = evaluate_regressor(
            poly_pipeline(alpha),
            bundle.X,
            bundle.regression_y,
            bundle.folds,
        )
        rows.append(
            {
                "alpha": alpha,
                **{key: metrics[key] for key in ("r2", "mae", "rmse")},
            }
        )
    best = max(rows, key=lambda row: row["r2"])
    return {
        "rows": rows,
        "best": best,
        "linear_ridge": regression_summary["best_ridge"],
        "feature_count": int(
            PolynomialFeatures(degree=2, include_bias=False)
            .fit_transform(np.zeros((1, len(bundle.features))))
            .shape[1]
        ),
    }


def _regressor_as_classifier(bundle, estimator) -> dict:
    oof = np.full(len(bundle.regression_y), np.nan, dtype=float)
    for train_idx, test_idx in bundle.folds:
        estimator.fit(bundle.X[train_idx], bundle.regression_y[train_idx])
        oof[test_idx] = estimator.predict(bundle.X[test_idx])
    label = bundle.classification_y
    results = {
        "auc_raw_prediction": float(roc_auc_score(label, oof)),
        "predictions": oof,
        "thresholds": [],
    }
    for threshold in THRESHOLDS:
        hard = (oof >= threshold).astype(int)
        results["thresholds"].append(
            {
                "threshold": threshold,
                "accuracy": float(accuracy_score(label, hard)),
                "f1": float(f1_score(label, hard, zero_division=0)),
                "precision": float(precision_score(label, hard, zero_division=0)),
                "recall": float(recall_score(label, hard, zero_division=0)),
            }
        )
    return results


def regression_as_classifier(bundle, classification_summary, regression_summary) -> dict:
    ridge = _regressor_as_classifier(
        bundle, ridge_estimator(regression_summary["best_ridge_row"]["alpha"])
    )
    tree = _regressor_as_classifier(bundle, _tree_from_summary(regression_summary["final_tree"]))
    return {
        "ridge": ridge,
        "tree": tree,
        "svm_best": classification_summary["best_metrics"],
        "svm_best_name": classification_summary["best_kernel"],
    }


def run_ablations(bundle, classification_summary=None, regression_summary=None) -> dict:
    if classification_summary is None:
        classification_summary = run_classification(bundle)
    if regression_summary is None:
        regression_summary = run_regression(bundle)
    return {
        "feature_ablation": feature_ablation(
            bundle, classification_summary, regression_summary
        ),
        "preprocessing_comparison": classification_summary["preprocessing_scan"],
        "single_split": single_split_comparison(bundle, regression_summary),
        "capacity": capacity_comparison(bundle, regression_summary),
        "regression_as_classifier": regression_as_classifier(
            bundle, classification_summary, regression_summary
        ),
    }


def printable_summary(summary: dict) -> dict:
    output = dict(summary)
    output["regression_as_classifier"] = {
        name: {key: value for key, value in values.items() if key != "predictions"}
        for name, values in output["regression_as_classifier"].items()
        if isinstance(values, dict)
    }
    output["regression_as_classifier"]["svm_best_name"] = summary[
        "regression_as_classifier"
    ]["svm_best_name"]
    return rounded_dict(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing the data files")
    parser.add_argument("--json", type=Path, help="Optional output JSON path")
    args = parser.parse_args()

    bundle = load_data(args.data)
    summary = run_ablations(bundle)
    text = json.dumps(printable_summary(summary), indent=2, ensure_ascii=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
