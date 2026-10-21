"""Bernoulli naive Bayes for MNIST, implemented with NumPy only."""

from __future__ import annotations

import numpy as np


class NaiveBayesClassifier:
    """Naive Bayes Protocol v1.

    Images are binarized with the threshold ``pixel > 32`` and modelled with
    independent Bernoulli pixel variables.  Laplace smoothing is controlled
    by ``alpha``.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.classes_: np.ndarray | None = None
        self.log_prior_: np.ndarray | None = None
        self.log_odds_: np.ndarray | None = None
        self.log_absent_sum_: np.ndarray | None = None

    @staticmethod
    def _validate_X(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != 784:
            raise ValueError(f"X must have shape (n_samples, 784), got {X.shape}")
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NaiveBayesClassifier":
        X = self._validate_X(X)
        y = np.asarray(y).reshape(-1)
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples")
        if len(X) == 0:
            raise ValueError("at least one training sample is required")

        # A threshold of 32 removes faint anti-aliasing while retaining strokes.
        binary = (X > 32).astype(np.float32, copy=False)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)

        class_counts = np.array(
            [(y == label).sum() for label in self.classes_], dtype=np.float64
        )
        smoothed_prior = class_counts + self.alpha
        self.log_prior_ = np.log(smoothed_prior / smoothed_prior.sum())

        # Count active pixels once per class, then estimate Bernoulli parameters.
        active_counts = np.stack(
            [binary[y == label].sum(axis=0) for label in self.classes_],
            axis=0,
        )
        p_active = (active_counts + self.alpha) / (
            class_counts[:, None] + 2.0 * self.alpha
        )
        p_inactive = 1.0 - p_active
        self.log_odds_ = np.log(p_active) - np.log(p_inactive)
        self.log_absent_sum_ = np.log(p_inactive).sum(axis=1)

        if self.log_prior_.shape != (n_classes,):
            raise RuntimeError("unexpected class-prior shape")
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        if (
            self.classes_ is None
            or self.log_prior_ is None
            or self.log_odds_ is None
            or self.log_absent_sum_ is None
        ):
            raise RuntimeError("fit must be called before prediction")
        X = self._validate_X(X)
        binary = (X > 32).astype(np.float32, copy=False)

        # For Bernoulli NB:
        # log P(x,y) = log P(y) + sum(x log p + (1-x) log(1-p)).
        return (
            binary @ self.log_odds_.T
            + self.log_absent_sum_[None, :]
            + self.log_prior_[None, :]
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_joint = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(log_joint, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_joint = self._joint_log_likelihood(X)
        log_joint = log_joint - log_joint.max(axis=1, keepdims=True)
        probabilities = np.exp(log_joint)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
