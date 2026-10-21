"""Small hand-designed Bayesian network for MNIST, using NumPy only."""

from __future__ import annotations

import numpy as np


# Each feature is a regional mean ink density discretized into five ordered
# states.  Thresholds are the 20/40/60/80% training quantiles, fixed as
# constants so extract_features remains standalone and deterministic.
_CELL_THRESHOLDS = np.array(
    [
        [0.000, 0.000, 0.000, 4.214],   # first-row left
        [0.000, 17.314, 32.400, 49.774],  # first-row centre
        [0.000, 0.000, 2.095, 12.905],  # first-row right
        [0.000, 0.302, 9.159, 28.444],  # upper-middle left
        [69.114, 89.414, 109.086, 132.971],  # upper-middle centre
        [0.000, 10.778, 29.968, 54.349],  # upper-middle right
        [0.000, 2.222, 15.197, 38.079],  # lower-middle left
        [65.771, 88.643, 111.571, 139.357],  # lower-middle centre
        [0.000, 2.651, 20.333, 48.619],  # lower-middle right
        [0.000, 0.000, 1.444, 14.746],  # bottom-row left
        [24.571, 38.214, 52.257, 69.786],  # bottom-row centre
        [0.000, 0.000, 0.000, 3.413],   # bottom-row right
    ],
    dtype=np.float32,
)

FEATURE_NAMES = (
    "row1_left_density",
    "row1_center_density",
    "row1_right_density",
    "row2_left_density",
    "row2_center_density",
    "row2_right_density",
    "row3_left_density",
    "row3_center_density",
    "row3_right_density",
    "row4_left_density",
    "row4_center_density",
    "row4_right_density",
)


def _digitize(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Map values to ordered states using four thresholds."""
    thresholds = np.asarray(thresholds, dtype=np.float32)
    return (values[:, None] > thresholds[None, :]).sum(axis=1).astype(np.int8)


def extract_features(X: np.ndarray) -> np.ndarray:
    """Extract 12 discrete image features from flattened 28x28 images.

    A 4x3 non-overlapping grid captures vertical position and regional stroke
    structure.  Each regional mean pixel intensity is mapped to one of five
    ordered density states.
    """
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError(f"X must have shape (n_samples, 784), got {X.shape}")
    images = X.astype(np.float32, copy=False).reshape(-1, 28, 28)

    row_splits = ((0, 7), (7, 14), (14, 21), (21, 28))
    column_splits = ((0, 9), (9, 19), (19, 28))
    cells = np.stack(
        [
            images[:, row_start:row_end, col_start:col_end].mean(axis=(1, 2))
            for row_start, row_end in row_splits
            for col_start, col_end in column_splits
        ],
        axis=1,
    )
    features = np.empty((len(images), 12), dtype=np.int8)
    for i in range(12):
        features[:, i] = _digitize(cells[:, i], _CELL_THRESHOLDS[i])
    return features


class BayesNetClassifier:
    """Small Bayesian Network Protocol v1.

    Structure: Y is the root and all feature nodes have Y as a parent.  Eight
    additional directed edges link adjacent regions within each grid row:
    left -> centre -> right.  Thus every feature node has at most two parents
    and there are no hidden variables.
    """

    feature_names = FEATURE_NAMES
    cardinalities = np.array([5] * 12, dtype=np.int64)
    feature_parents = {
        1: (0,),
        2: (1,),
        4: (3,),
        5: (4,),
        7: (6,),
        8: (7,),
        10: (9,),
        11: (10,),
    }

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.classes_: np.ndarray | None = None
        self.log_prior_: np.ndarray | None = None
        self.log_cpts_: list[np.ndarray] = []

    def _parents(self, feature_index: int) -> tuple[int, ...]:
        return self.feature_parents.get(feature_index, ())

    def _parent_codes(
        self, feature_values: np.ndarray, class_index: np.ndarray | int, feature_index: int
    ) -> np.ndarray:
        code = np.asarray(class_index, dtype=np.int64)
        for parent in self._parents(feature_index):
            code = code * self.cardinalities[parent] + feature_values[:, parent]
        return code

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesNetClassifier":
        features = extract_features(X)
        y = np.asarray(y).reshape(-1)
        if len(features) != len(y):
            raise ValueError("X and y must contain the same number of samples")
        if len(features) == 0:
            raise ValueError("at least one training sample is required")

        self.classes_ = np.unique(y)
        self.class_to_index_ = {int(label): i for i, label in enumerate(self.classes_)}
        unknown = set(np.unique(y).tolist()) - set(self.class_to_index_)
        if unknown:
            raise ValueError(f"unknown labels: {sorted(unknown)}")
        class_index = np.array([self.class_to_index_[int(v)] for v in y])
        class_counts = np.bincount(
            class_index, minlength=len(self.classes_)
        ).astype(np.float64)
        smoothed_prior = class_counts + self.alpha
        self.log_prior_ = np.log(smoothed_prior / smoothed_prior.sum())

        self.log_cpts_ = []
        n_classes = len(self.classes_)
        for feature_index in range(features.shape[1]):
            n_parent_states = n_classes
            for parent in self._parents(feature_index):
                n_parent_states *= int(self.cardinalities[parent])
            n_child_states = int(self.cardinalities[feature_index])
            parent_codes = self._parent_codes(
                features, class_index, feature_index
            )
            joint_codes = (
                parent_codes * n_child_states + features[:, feature_index]
            )
            counts = np.bincount(
                joint_codes, minlength=n_parent_states * n_child_states
            ).reshape(n_parent_states, n_child_states)
            probabilities = (counts + self.alpha) / (
                counts.sum(axis=1, keepdims=True) + self.alpha * n_child_states
            )
            self.log_cpts_.append(np.log(probabilities))
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None or self.log_prior_ is None:
            raise RuntimeError("fit must be called before prediction")
        features = extract_features(X)
        n_samples = len(features)
        n_classes = len(self.classes_)
        scores = np.broadcast_to(
            self.log_prior_[None, :], (n_samples, n_classes)
        ).copy()

        for feature_index, log_cpt in enumerate(self.log_cpts_):
            for class_index in range(n_classes):
                parent_code = self._parent_codes(
                    features, class_index, feature_index
                )
                scores[:, class_index] += log_cpt[
                    parent_code, features[:, feature_index]
                ]
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_joint = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(log_joint, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_joint = self._joint_log_likelihood(X)
        log_joint = log_joint - log_joint.max(axis=1, keepdims=True)
        probabilities = np.exp(log_joint)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
