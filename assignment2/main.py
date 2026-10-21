"""Train and evaluate both Assignment 2 classifiers on MNIST."""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bayes_net import BayesNetClassifier, extract_features
from naive_bayes import NaiveBayesClassifier


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic = stream.read(4)
        if len(magic) != 4:
            raise ValueError(f"invalid IDX header in {path}")
        dtype_code, dimensions = magic[2], magic[3]
        dtype_map = {
            0x08: np.uint8,
            0x09: np.int8,
            0x0B: np.dtype(">i2"),
            0x0C: np.dtype(">i4"),
        }
        if dtype_code not in dtype_map:
            raise ValueError(f"unsupported IDX datatype {dtype_code:#x}")
        shape = tuple(struct.unpack(">I", stream.read(4))[0] for _ in range(dimensions))
        data = np.frombuffer(stream.read(), dtype=dtype_map[dtype_code])
        if data.size != int(np.prod(shape)):
            raise ValueError(f"unexpected data length in {path}")
        return data.reshape(shape)


def load_mnist(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train = _read_idx(data_dir / "train-images-idx3-ubyte.gz")
    y_train = _read_idx(data_dir / "train-labels-idx1-ubyte.gz").astype(np.int64)
    X_test = _read_idx(data_dir / "t10k-images-idx3-ubyte.gz")
    y_test = _read_idx(data_dir / "t10k-labels-idx1-ubyte.gz").astype(np.int64)
    return (
        X_train.reshape(len(X_train), 784),
        y_train,
        X_test.reshape(len(X_test), 784),
        y_test,
    )


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10
) -> tuple[dict[str, object], np.ndarray]:
    confusion = np.bincount(
        y_true.astype(np.int64) * n_classes + y_pred.astype(np.int64),
        minlength=n_classes * n_classes,
    ).reshape(n_classes, n_classes)
    true_positive = np.diag(confusion).astype(np.float64)
    predicted = confusion.sum(axis=0)
    actual = confusion.sum(axis=1)
    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        actual,
        out=np.zeros_like(true_positive),
        where=actual != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    metrics = {
        "accuracy": float(true_positive.sum() / len(y_true)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
    }
    return metrics, confusion


def plot_confusion_matrices(
    confusion_nb: np.ndarray, confusion_bn: np.ndarray, output: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    for axis, matrix, title in zip(
        axes,
        (confusion_nb, confusion_bn),
        ("Naive Bayes", "Small Bayesian Network"),
    ):
        image = axis.imshow(matrix, cmap="Blues", interpolation="nearest")
        axis.set_title(title)
        axis.set_xlabel("Predicted digit")
        axis.set_ylabel("True digit")
        axis.set_xticks(range(10))
        axis.set_yticks(range(10))
        threshold = matrix.max() * 0.55
        for row in range(10):
            for column in range(10):
                value = int(matrix[row, column])
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if value > threshold else "#172033",
                )
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Count")
    fig.suptitle("MNIST test-set confusion matrices (10,000 images)", fontsize=14)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_errors(
    X_test: np.ndarray,
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    output: Path,
) -> None:
    model_names = list(predictions)
    chosen: dict[str, list[int]] = {}
    for model_name in model_names:
        confusion = np.bincount(
            y_test * 10 + predictions[model_name], minlength=100
        ).reshape(10, 10)
        np.fill_diagonal(confusion, 0)
        error_pairs = np.dstack(
            np.unravel_index(np.argsort(confusion.ravel())[::-1], confusion.shape)
        )[0]
        wrong = np.flatnonzero(predictions[model_name] != y_test)
        picks: list[int] = []
        for true_label, predicted_label in error_pairs:
            matches = wrong[
                (y_test[wrong] == true_label)
                & (predictions[model_name][wrong] == predicted_label)
            ]
            if len(matches):
                picks.append(int(matches[0]))
            if len(picks) == 6:
                break
        chosen[model_name] = picks

    fig, axes = plt.subplots(
        len(model_names), 6, figsize=(11.5, 4.1), constrained_layout=True
    )
    for row, model_name in enumerate(model_names):
        for column, index in enumerate(chosen[model_name]):
            axis = axes[row, column]
            axis.imshow(X_test[index].reshape(28, 28), cmap="gray_r")
            axis.set_title(
                f"true {y_test[index]} / pred {predictions[model_name][index]}",
                fontsize=9,
            )
            axis.axis("off")
        axes[row, 0].text(
            -0.32,
            0.5,
            model_name,
            transform=axes[row, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    fig.suptitle("Representative misclassifications", fontsize=14)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_network(output: Path) -> None:
    positions = {"Y": (5.0, 7.6)}
    for row in range(4):
        for column in range(3):
            positions[str(row * 3 + column)] = (
                2.5 + 2.5 * column,
                5.8 - 1.45 * row,
            )
    labels = {
        "Y": "Y",
        **{
            str(row * 3 + column): f"R{row + 1}-{'LCR'[column]}"
            for row in range(4)
            for column in range(3)
        },
    }
    fig, axis = plt.subplots(figsize=(10.5, 8.3))
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 8.5)

    for node in positions:
        if node != "Y":
            axis.annotate(
                "",
                xy=positions[node],
                xytext=positions["Y"],
                arrowprops=dict(
                    arrowstyle="-|>", color="#a8b1bf", lw=1.05, shrinkA=19, shrinkB=19
                ),
            )
    feature_edges = [
        (row * 3 + column, row * 3 + column + 1)
        for row in range(4)
        for column in range(2)
    ]
    for source, target in feature_edges:
        axis.annotate(
            "",
            xy=positions[str(target)],
            xytext=positions[str(source)],
            arrowprops=dict(
                arrowstyle="-|>", color="#1e6f8e", lw=2.2, shrinkA=19, shrinkB=19
            ),
        )
    for node, (x, y) in positions.items():
        facecolor = "#153b66" if node == "Y" else "#e8f1f7"
        textcolor = "white" if node == "Y" else "#183452"
        axis.scatter(
            [x], [y], s=2700, color=facecolor, edgecolor="#153b66", linewidth=1.5
        )
        axis.text(
            x, y, labels[node], ha="center", va="center", color=textcolor,
            fontsize=10.5, fontweight="bold"
        )
    axis.set_title("Hand-designed small Bayesian network", fontsize=15, pad=14)
    axis.text(
        5.0,
        6.75,
        "grey edges: Y -> feature;  blue edges: horizontal spatial dependencies",
        ha="center",
        fontsize=10,
        color="#465568",
    )
    axis.axis("off")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assignment2-data" / "mnist",
        help="directory containing the four MNIST .gz files",
    )
    parser.add_argument(
        "--figures-dir", type=Path, default=Path(__file__).resolve().parent / "figures"
    )
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parent / "results.json"
    )
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        raise FileNotFoundError(
            f"MNIST directory not found: {args.data_dir}. Pass --data-dir explicitly."
        )
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)

    print("Loading MNIST...")
    X_train, y_train, X_test, y_test = load_mnist(args.data_dir)
    print(f"train={X_train.shape}, test={X_test.shape}")

    models = {
        "naive_bayes": NaiveBayesClassifier(alpha=1.0),
        "bayes_net": BayesNetClassifier(alpha=1.0),
    }
    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}
    result_metrics: dict[str, dict[str, object]] = {}
    confusions: dict[str, np.ndarray] = {}

    for name, model in models.items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions[name] = model.predict(X_test)
        probabilities[name] = model.predict_proba(X_test)
        predict_seconds = time.perf_counter() - started
        metrics, confusion = classification_metrics(y_test, predictions[name])
        metrics["fit_seconds"] = fit_seconds
        metrics["predict_seconds"] = predict_seconds
        metrics["confusion_matrix"] = confusion.tolist()
        result_metrics[name] = metrics
        confusions[name] = confusion
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, "
            f"fit={fit_seconds:.2f}s, predict={predict_seconds:.2f}s"
        )

    results = {
        "dataset": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "classes": list(range(10)),
        },
        "models": result_metrics,
    }
    args.results.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_confusion_matrices(
        confusions["naive_bayes"],
        confusions["bayes_net"],
        args.figures_dir / "confusion_matrices.png",
    )
    plot_errors(
        X_test,
        y_test,
        predictions,
        args.figures_dir / "misclassified_examples.png",
    )
    plot_network(args.figures_dir / "bayesian_network.png")

    feature_table = extract_features(X_train[:10])
    print(f"feature matrix for 10 images: {feature_table.shape}")
    print(f"Saved results to {args.results}")
    print(f"Saved figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
