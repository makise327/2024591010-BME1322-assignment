"""Shared utilities for Assignment 4.

The data are deliberately not vendored with this submission.  Set
``ASSIGNMENT4_DATA`` or pass ``data_dir=...`` to the public loader.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
LABEL = "num"


def _is_data_dir(path: Path) -> bool:
    return (path / "heart_cleveland.csv").is_file() and (path / "splits.json").is_file()


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Find the supplied course data directory without requiring a fixed drive."""
    if data_dir is not None:
        path = Path(data_dir).expanduser().resolve()
        if _is_data_dir(path):
            return path
        raise FileNotFoundError(f"Data files not found in: {path}")

    env_path = os.getenv("ASSIGNMENT4_DATA")
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if _is_data_dir(path):
            return path
        raise FileNotFoundError("ASSIGNMENT4_DATA does not contain the required files")

    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd() / "assignment4-data",
        here / "assignment4-data",
        here.parent / "assignment4-data",
        here.parent.parent / "assignment4-data",
    ]

    # The supplied Windows bundle uses assignment4-data/assignment4-data/.
    for base in list(candidates):
        candidates.append(base / "assignment4-data")

    # Also support the exact nested layout used by the course bundle.
    for drive in {"C:", "D:", "E:"}:
        root = Path(f"{drive}/")
        if not root.exists():
            continue
        for match in root.glob("*/assignment4-data"):
            candidates.extend([match, match / "assignment4-data"])

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved not in seen and _is_data_dir(resolved):
            return resolved
        seen.add(resolved)

    raise FileNotFoundError(
        "Could not locate heart_cleveland.csv and splits.json. "
        "Place assignment4-data beside assignment4/ or set ASSIGNMENT4_DATA."
    )


@dataclass(frozen=True)
class DataBundle:
    data_dir: Path
    frame: pd.DataFrame
    features: list[str]
    X: np.ndarray
    classification_y: np.ndarray
    regression_y: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]


def load_data(data_dir: str | Path | None = None) -> DataBundle:
    root = resolve_data_dir(data_dir)
    frame = pd.read_csv(root / "heart_cleveland.csv")
    features = [name for name in frame.columns if name != LABEL]
    X = frame[features].to_numpy(dtype=float)
    regression_y = frame[LABEL].to_numpy(dtype=float)
    classification_y = (regression_y > 0).astype(int)

    with (root / "splits.json").open(encoding="utf-8") as stream:
        test_folds = json.load(stream)["cleveland"]["folds"]
    all_indices = np.arange(len(frame))
    folds = [
        (np.setdiff1d(all_indices, np.asarray(test, dtype=int)), np.asarray(test, dtype=int))
        for test in test_folds
    ]
    return DataBundle(
        data_dir=root,
        frame=frame,
        features=features,
        X=X,
        classification_y=classification_y,
        regression_y=regression_y,
        folds=folds,
    )


def make_pipeline(model, *, scale: bool, impute: bool = True) -> Pipeline:
    steps = []
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def _positive_class_scores(estimator: Pipeline, X: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
    elif hasattr(estimator, "predict_proba"):
        scores = estimator.predict_proba(X)[:, 1]
    else:
        raise TypeError("Estimator must expose decision_function or predict_proba")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 2:
        scores = scores[:, 1]
    return scores


def _classification_fold_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, prediction),
        "precision": precision_score(y_true, prediction, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, prediction, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, prediction, pos_label=1, zero_division=0),
        "precision_neg": precision_score(y_true, prediction, pos_label=0, zero_division=0),
        "recall_neg": recall_score(y_true, prediction, pos_label=0, zero_division=0),
        "f1_neg": f1_score(y_true, prediction, pos_label=0, zero_division=0),
    }


def evaluate_classifier(
    estimator: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
    *,
    collect_train_auc: bool = False,
) -> dict:
    """Evaluate with fold-wise means and a complete out-of-fold score vector."""
    fold_rows = []
    oof_prediction = np.full(len(y), -1, dtype=int)
    oof_score = np.full(len(y), np.nan, dtype=float)
    train_aucs = []

    for train_idx, test_idx in folds:
        estimator.fit(X[train_idx], y[train_idx])
        prediction = estimator.predict(X[test_idx])
        score = _positive_class_scores(estimator, X[test_idx])
        row = _classification_fold_metrics(y[test_idx], prediction)
        row["auc"] = roc_auc_score(y[test_idx], score)
        if collect_train_auc:
            train_score = _positive_class_scores(estimator, X[train_idx])
            row["train_auc"] = roc_auc_score(y[train_idx], train_score)
            train_aucs.append(row["train_auc"])
        fold_rows.append(row)
        oof_prediction[test_idx] = prediction
        oof_score[test_idx] = score

    result = {
        metric: float(np.mean([row[metric] for row in fold_rows]))
        for metric in fold_rows[0]
    }
    result["auc_oof"] = float(roc_auc_score(y, oof_score))
    result["specificity"] = result["recall_neg"]
    result["sensitivity"] = result["recall"]
    result["confusion_matrix"] = confusion_matrix(y, oof_prediction).tolist()
    result["_oof_prediction"] = oof_prediction
    result["_oof_score"] = oof_score
    result["_fold_rows"] = fold_rows
    if collect_train_auc:
        result["train_auc"] = float(np.mean(train_aucs))
    return result


def evaluate_regressor(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    folds: Iterable[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Evaluate regression with the same fold-wise protocol as baselines.py."""
    fold_rows = []
    oof_prediction = np.full(len(y), np.nan, dtype=float)
    structural = []

    for train_idx, test_idx in folds:
        estimator.fit(X[train_idx], y[train_idx])
        prediction = estimator.predict(X[test_idx])
        fold_rows.append(
            {
                "r2": r2_score(y[test_idx], prediction),
                "mae": mean_absolute_error(y[test_idx], prediction),
                "mse": mean_squared_error(y[test_idx], prediction),
            }
        )
        oof_prediction[test_idx] = prediction

        model = estimator
        while hasattr(model, "named_steps"):
            model = model.named_steps["model"]
        if hasattr(model, "get_n_leaves") and hasattr(model, "get_depth"):
            leaves = model.get_n_leaves()
            structural.append(
                {
                    "leaves": float(leaves),
                    "depth": float(model.get_depth()),
                    "mean_leaf_train_samples": float(len(train_idx) / leaves),
                }
            )

    result = {
        "r2": float(np.mean([row["r2"] for row in fold_rows])),
        "mae": float(np.mean([row["mae"] for row in fold_rows])),
        # This matches baselines.py: sqrt of the mean fold MSE, not mean(fold RMSE).
        "rmse": float(np.sqrt(np.mean([row["mse"] for row in fold_rows]))),
    }
    result["r2_oof"] = float(r2_score(y, oof_prediction))
    result["mae_oof"] = float(mean_absolute_error(y, oof_prediction))
    result["rmse_oof"] = float(np.sqrt(mean_squared_error(y, oof_prediction)))
    if structural:
        for key in structural[0]:
            result[key] = float(np.mean([row[key] for row in structural]))

    # The naive mean reference, computed from each training fold.
    reference_rows = []
    for train_idx, test_idx in folds:
        train_mean = float(np.mean(y[train_idx]))
        prediction = np.full(len(test_idx), train_mean)
        reference_rows.append(
            {
                "r2": r2_score(y[test_idx], prediction),
                "mae": mean_absolute_error(y[test_idx], prediction),
                "rmse": float(np.sqrt(mean_squared_error(y[test_idx], prediction))),
            }
        )
    result["mean_reference"] = {
        metric: float(np.mean([row[metric] for row in reference_rows]))
        for metric in reference_rows[0]
    }
    result["_oof_prediction"] = oof_prediction
    result["_fold_rows"] = fold_rows
    return result


def unwrap_model(estimator):
    model = estimator
    while hasattr(model, "named_steps"):
        model = model.named_steps["model"]
    return model


def rounded_dict(values: dict, exclude_private: bool = True) -> dict:
    result = {}
    for key, value in values.items():
        if exclude_private and key.startswith("_"):
            continue
        if isinstance(value, float):
            result[key] = round(value, 6)
        elif isinstance(value, dict):
            result[key] = rounded_dict(value)
        else:
            result[key] = value
    return result
