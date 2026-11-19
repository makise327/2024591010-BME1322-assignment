"""Task B: regression-tree complexity control and Ridge regularisation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from common import (
    SEED,
    evaluate_regressor,
    load_data,
    make_pipeline,
    rounded_dict,
    unwrap_model,
)

DEPTHS = (1, 2, 3, 4, 5, 6, 8, None)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def tree_estimator(max_depth=None, ccp_alpha=0.0):
    model = DecisionTreeRegressor(
        max_depth=max_depth,
        ccp_alpha=ccp_alpha,
        random_state=SEED,
    )
    return make_pipeline(model, scale=False)


def ridge_estimator(alpha: float):
    return make_pipeline(Ridge(alpha=alpha), scale=True)


def scan_tree_depth(bundle) -> list[dict]:
    rows = []
    for depth in DEPTHS:
        metrics = evaluate_regressor(
            tree_estimator(max_depth=depth),
            bundle.X,
            bundle.regression_y,
            bundle.folds,
        )
        rows.append(
            {
                "max_depth": "None" if depth is None else str(depth),
                **{
                    key: metrics[key]
                    for key in (
                        "r2",
                        "mae",
                        "rmse",
                        "leaves",
                        "depth",
                        "mean_leaf_train_samples",
                    )
                },
            }
        )
    return rows


def ccp_candidates(bundle) -> list[float]:
    """Collect candidates from each training fold, avoiding test-fold labels."""
    values = []
    for train_idx, _ in bundle.folds:
        tree = DecisionTreeRegressor(random_state=SEED)
        tree.fit(bundle.X[train_idx], bundle.regression_y[train_idx])
        alphas = tree.cost_complexity_pruning_path(
            bundle.X[train_idx], bundle.regression_y[train_idx]
        ).ccp_alphas
        values.extend(float(value) for value in alphas if value > 0)
    positive = np.unique(np.asarray(values, dtype=float))
    if len(positive) > 28:
        indices = np.unique(
            np.round(np.linspace(0, len(positive) - 1, 28)).astype(int)
        )
        positive = positive[indices]
    return [0.0, *positive.tolist()]


def scan_ccp(bundle) -> list[dict]:
    rows = []
    for alpha in ccp_candidates(bundle):
        metrics = evaluate_regressor(
            tree_estimator(ccp_alpha=alpha),
            bundle.X,
            bundle.regression_y,
            bundle.folds,
        )
        rows.append(
            {
                "ccp_alpha": float(alpha),
                **{
                    key: metrics[key]
                    for key in (
                        "r2",
                        "mae",
                        "rmse",
                        "leaves",
                        "depth",
                        "mean_leaf_train_samples",
                    )
                },
            }
        )
    return rows


def _best_by_r2(rows: list[dict]) -> dict:
    return max(rows, key=lambda row: (row["r2"], -row.get("leaves", 0.0)))


def scan_ridge(bundle) -> list[dict]:
    rows = []
    for alpha in RIDGE_ALPHAS:
        metrics = evaluate_regressor(
            ridge_estimator(alpha),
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
    return rows


def full_coefficients(bundle, alpha: float) -> dict:
    estimator = ridge_estimator(alpha)
    estimator.fit(bundle.X, bundle.regression_y)
    model = unwrap_model(estimator)
    return {
        feature: float(coefficient)
        for feature, coefficient in zip(bundle.features, model.coef_)
    }


def run_regression(bundle, data_dir=None) -> dict:
    if bundle is None:
        bundle = load_data(data_dir)

    depth_scan = scan_tree_depth(bundle)
    ccp_scan = scan_ccp(bundle)
    ridge_scan = scan_ridge(bundle)

    fixed_tree = evaluate_regressor(
        tree_estimator(max_depth=3),
        bundle.X,
        bundle.regression_y,
        bundle.folds,
    )
    fixed_ridge = evaluate_regressor(
        ridge_estimator(1.0),
        bundle.X,
        bundle.regression_y,
        bundle.folds,
    )

    best_depth = _best_by_r2(depth_scan)
    best_tree = evaluate_regressor(
        tree_estimator(
            max_depth=None
            if best_depth["max_depth"] == "None"
            else int(best_depth["max_depth"])
        ),
        bundle.X,
        bundle.regression_y,
        bundle.folds,
    )

    best_ccp = _best_by_r2(ccp_scan)
    best_pruned = evaluate_regressor(
        tree_estimator(ccp_alpha=best_ccp["ccp_alpha"]),
        bundle.X,
        bundle.regression_y,
        bundle.folds,
    )

    if best_pruned["r2"] > best_tree["r2"]:
        final_tree = {
            "method": "Cost-complexity pruning",
            "max_depth": None,
            "ccp_alpha": best_ccp["ccp_alpha"],
            "metrics": best_pruned,
        }
    else:
        final_tree = {
            "method": "Pre-pruning by max_depth",
            "max_depth": None
            if best_depth["max_depth"] == "None"
            else int(best_depth["max_depth"]),
            "ccp_alpha": 0.0,
            "metrics": best_tree,
        }

    best_ridge_row = _best_by_r2(ridge_scan)
    best_ridge = evaluate_regressor(
        ridge_estimator(best_ridge_row["alpha"]),
        bundle.X,
        bundle.regression_y,
        bundle.folds,
    )
    coefficients = {
        f"alpha={alpha:g}": full_coefficients(bundle, alpha)
        for alpha in (0.01, 1.0, best_ridge_row["alpha"])
    }

    # Find a real R2/MAE ranking reversal in the depth scan.
    reversals = []
    for i, left in enumerate(depth_scan):
        for right in depth_scan[i + 1 :]:
            if (left["r2"] - right["r2"]) * (left["mae"] - right["mae"]) < 0:
                reversals.append(
                    {
                        "shallower": left,
                        "deeper": right,
                        "r2_winner": left if left["r2"] > right["r2"] else right,
                        "mae_winner": left if left["mae"] < right["mae"] else right,
                    }
                )

    return {
        "depth_scan": depth_scan,
        "ccp_scan": ccp_scan,
        "ridge_scan": ridge_scan,
        "fixed_tree": fixed_tree,
        "fixed_ridge": fixed_ridge,
        "best_depth": best_depth,
        "best_tree": best_tree,
        "best_ccp": best_ccp,
        "best_pruned": best_pruned,
        "final_tree": final_tree,
        "best_ridge_row": best_ridge_row,
        "best_ridge": best_ridge,
        "coefficients": coefficients,
        "reversals": reversals,
    }


def printable_summary(summary: dict) -> dict:
    keep = (
        "depth_scan",
        "ccp_scan",
        "ridge_scan",
        "fixed_tree",
        "fixed_ridge",
        "best_depth",
        "best_tree",
        "best_ccp",
        "best_pruned",
        "final_tree",
        "best_ridge_row",
        "best_ridge",
        "coefficients",
    )
    output = {key: summary[key] for key in keep}
    return rounded_dict(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing the data files")
    parser.add_argument("--json", type=Path, help="Optional output JSON path")
    args = parser.parse_args()

    bundle = load_data(args.data)
    summary = run_regression(bundle)
    text = json.dumps(printable_summary(summary), indent=2, ensure_ascii=False)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
