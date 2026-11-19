"""Task A: linear and RBF SVM classification on the fixed five folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from common import (
    evaluate_classifier,
    load_data,
    make_pipeline,
    rounded_dict,
)

C_VALUES = (0.1, 1.0, 10.0, 100.0)
GAMMA_VALUES = ("scale", 0.01, 0.1, 1.0)


def make_svm(kernel: str, C: float, gamma="scale", *, scale: bool = True):
    model = SVC(kernel=kernel, C=C, gamma=gamma)
    return make_pipeline(model, scale=scale)


def _best_by_auc(rows: list[dict], *tie_fields: str) -> dict:
    return sorted(
        rows,
        key=lambda row: (
            -row["auc"],
            *(row[field] if not isinstance(row[field], str) else 10**9 for field in tie_fields),
        ),
    )[0]


def scan_linear_C(bundle, scale: bool = True) -> list[dict]:
    rows = []
    for C in C_VALUES:
        metrics = evaluate_classifier(
            make_svm("linear", C, scale=scale),
            bundle.X,
            bundle.classification_y,
            bundle.folds,
        )
        rows.append(
            {
                "C": C,
                "scaled": scale,
                **{key: metrics[key] for key in ("accuracy", "precision", "recall", "f1", "auc")},
            }
        )
    return rows


def scan_rbf_grid(bundle, scale: bool = True) -> list[dict]:
    rows = []
    for C in C_VALUES:
        for gamma in GAMMA_VALUES:
            metrics = evaluate_classifier(
                make_svm("rbf", C, gamma, scale=scale),
                bundle.X,
                bundle.classification_y,
                bundle.folds,
                collect_train_auc=True,
            )
            rows.append(
                {
                    "C": C,
                    "gamma": gamma,
                    "scaled": scale,
                    **{
                        key: metrics[key]
                        for key in (
                            "accuracy",
                            "precision",
                            "recall",
                            "f1",
                            "auc",
                            "train_auc",
                        )
                    },
                    "gap": metrics["train_auc"] - metrics["auc"],
                }
            )
    return rows


def scan_preprocessing_C(bundle) -> list[dict]:
    rows = []
    for kernel in ("linear", "rbf"):
        for scale in (True, False):
            C_scan = scan_linear_C(bundle, scale=scale) if kernel == "linear" else [
                {
                    "C": C,
                    "scaled": scale,
                    **{
                        key: value
                        for key, value in evaluate_classifier(
                            make_svm("rbf", C, "scale", scale=scale),
                            bundle.X,
                            bundle.classification_y,
                            bundle.folds,
                        ).items()
                        if key in ("accuracy", "precision", "recall", "f1", "auc")
                    },
                }
                for C in C_VALUES
            ]
            best = _best_by_auc(C_scan, "C")
            rows.append(
                {
                    "kernel": kernel,
                    "scaled": scale,
                    "best_C": best["C"],
                    "best_auc": best["auc"],
                    "scan": [
                        {
                            "C": row["C"],
                            "auc": row["auc"],
                            "accuracy": row["accuracy"],
                        }
                        for row in C_scan
                    ],
                }
            )
    return rows


def hard_label_auc(bundle, kernel: str, C: float, gamma="scale") -> float:
    """Diagnostic only: deliberately quantize scores to investigate AUC口径."""
    oof_hard = np.full(len(bundle.classification_y), np.nan)

    for train_idx, test_idx in bundle.folds:
        estimator = make_svm(kernel, C, gamma)
        estimator.fit(bundle.X[train_idx], bundle.classification_y[train_idx])
        oof_hard[test_idx] = estimator.predict(bundle.X[test_idx])
    return float(
        roc_auc_score(bundle.classification_y, np.asarray(oof_hard, dtype=float))
    )


def run_classification(bundle, data_dir=None) -> dict:
    if bundle is None:
        bundle = load_data(data_dir)

    fixed = {
        "linear_C1": evaluate_classifier(
            make_svm("linear", 1.0),
            bundle.X,
            bundle.classification_y,
            bundle.folds,
        ),
        "rbf_C1_gamma_scale": evaluate_classifier(
            make_svm("rbf", 1.0, "scale"),
            bundle.X,
            bundle.classification_y,
            bundle.folds,
        ),
    }

    linear_scan = scan_linear_C(bundle)
    rbf_grid = scan_rbf_grid(bundle)
    best_linear = _best_by_auc(linear_scan, "C")
    best_rbf = _best_by_auc(rbf_grid, "C", "gamma")

    best_linear_metrics = evaluate_classifier(
        make_svm("linear", best_linear["C"]),
        bundle.X,
        bundle.classification_y,
        bundle.folds,
    )
    best_rbf_metrics = evaluate_classifier(
        make_svm("rbf", best_rbf["C"], best_rbf["gamma"]),
        bundle.X,
        bundle.classification_y,
        bundle.folds,
    )

    best_kernel = (
        "Linear SVM"
        if best_linear_metrics["auc"] >= best_rbf_metrics["auc"]
        else "RBF SVM"
    )
    best_metrics = (
        best_linear_metrics if best_kernel == "Linear SVM" else best_rbf_metrics
    )

    preprocessing = scan_preprocessing_C(bundle)
    hard_auc = {
        "linear": hard_label_auc(bundle, "linear", best_linear["C"]),
        "rbf": hard_label_auc(
            bundle, "rbf", best_rbf["C"], gamma=best_rbf["gamma"]
        ),
    }

    majority = float(
        max(bundle.classification_y.mean(), 1 - bundle.classification_y.mean())
    )
    summary = {
        "fixed": fixed,
        "linear_scan": linear_scan,
        "rbf_grid": rbf_grid,
        "best_linear": best_linear,
        "best_rbf": best_rbf,
        "best_linear_metrics": best_linear_metrics,
        "best_rbf_metrics": best_rbf_metrics,
        "best_kernel": best_kernel,
        "best_metrics": best_metrics,
        "preprocessing_scan": preprocessing,
        "hard_label_auc": hard_auc,
        "majority_accuracy": majority,
    }
    return summary


def printable_summary(summary: dict) -> dict:
    return rounded_dict(
        {
            "best_kernel": summary["best_kernel"],
            "best_linear": summary["best_linear"],
            "best_rbf": summary["best_rbf"],
            "linear_scan": summary["linear_scan"],
            "rbf_grid": summary["rbf_grid"],
            "fixed": summary["fixed"],
            "best_linear_metrics": summary["best_linear_metrics"],
            "best_rbf_metrics": summary["best_rbf_metrics"],
            "preprocessing_scan": summary["preprocessing_scan"],
            "hard_label_auc": summary["hard_label_auc"],
            "majority_accuracy": summary["majority_accuracy"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing the data files")
    parser.add_argument("--json", type=Path, help="Optional output JSON path")
    args = parser.parse_args()

    bundle = load_data(args.data)
    summary = run_classification(bundle)
    output = printable_summary(summary)
    text = json.dumps(output, indent=2, ensure_ascii=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
