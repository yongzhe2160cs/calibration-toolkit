"""Post-hoc recalibration: temperature scaling and Platt scaling.

Both are fit on a held-out split and then applied to fresh predictions. Fitting
on the same data you evaluate on leaks information and understates the residual
calibration error — always use a holdout.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, log_softmax, softmax

from ._core import EPS

__all__ = ["TemperatureScaler", "PlattScaler"]


def _logit(p: NDArray[np.float64]) -> NDArray[np.float64]:
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p) - np.log1p(-p)


class TemperatureScaler:
    """Single-parameter temperature scaling (Guo et al., 2017).

    Divides logits by a learned scalar ``T`` before the softmax/sigmoid, fitting
    ``T`` by minimizing NLL on a holdout. ``T > 1`` softens overconfident
    predictions; ``T < 1`` sharpens underconfident ones. It is *accuracy
    preserving* — argmax predictions never change.

    Parameters
    ----------
    input
        ``"logits"`` (default) — ``X`` holds raw logits: 1-D for binary,
        2-D ``(n, n_classes)`` for multiclass.
        ``"probs"`` — ``X`` holds probabilities; logits are recovered via
        ``logit(p)`` (binary, exact) or ``log(p)`` (multiclass, exact up to the
        additive constant that the softmax cancels).
    """

    def __init__(self, input: str = "logits") -> None:  # noqa: A002 - mirrors sklearn-ish API
        if input not in {"logits", "probs"}:
            raise ValueError("input must be 'logits' or 'probs'")
        self.input = input
        self.temperature_: float | None = None

    def _to_logits(self, X: NDArray | list) -> NDArray[np.float64]:
        arr = np.asarray(X, dtype=np.float64)
        if self.input == "logits":
            return arr
        if arr.ndim == 1:
            return _logit(arr)
        return np.log(np.clip(arr, EPS, 1.0))

    @staticmethod
    def _apply(logits: NDArray[np.float64]) -> NDArray[np.float64]:
        if logits.ndim == 1:
            return expit(logits)
        return softmax(logits, axis=1)

    @staticmethod
    def _nll(logits: NDArray[np.float64], labels: NDArray) -> float:
        if logits.ndim == 1:
            # binary: stable BCE-with-logits
            z = logits
            y = labels.astype(np.float64)
            return float(np.mean(np.logaddexp(0.0, z) - y * z))
        ls = log_softmax(logits, axis=1)
        n = logits.shape[0]
        return float(-np.mean(ls[np.arange(n), labels]))

    def fit(self, X: NDArray | list, labels: NDArray | list) -> TemperatureScaler:
        logits = self._to_logits(X)
        labels = np.asarray(labels)

        def objective(t: float) -> float:
            return self._nll(logits / t, labels)

        res = minimize_scalar(objective, bounds=(0.02, 50.0), method="bounded")
        self.temperature_ = float(res.x)
        return self

    def transform(self, X: NDArray | list) -> NDArray[np.float64]:
        if self.temperature_ is None:
            raise RuntimeError("call fit() before transform()")
        logits = self._to_logits(X)
        return self._apply(logits / self.temperature_)

    def fit_transform(self, X, labels) -> NDArray[np.float64]:
        return self.fit(X, labels).transform(X)


class PlattScaler:
    """Platt scaling for **binary** predictions (Platt, 1999).

    Fits ``p' = sigmoid(a * logit(p) + b)`` by minimizing NLL on a holdout. With
    two free parameters it can correct both sharpness (``a``) and bias (``b``),
    generalizing temperature scaling for the binary case.

    Parameters
    ----------
    input
        ``"probs"`` (default) — ``X`` is the predicted positive-class
        probability. ``"logits"`` — ``X`` is the score/logit directly.
    """

    def __init__(self, input: str = "probs") -> None:  # noqa: A002
        if input not in {"logits", "probs"}:
            raise ValueError("input must be 'logits' or 'probs'")
        self.input = input
        self.a_: float | None = None
        self.b_: float | None = None

    def _to_score(self, X: NDArray | list) -> NDArray[np.float64]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError("PlattScaler is binary-only; X must be 1-D")
        return arr if self.input == "logits" else _logit(arr)

    def fit(self, X: NDArray | list, labels: NDArray | list) -> PlattScaler:
        z = self._to_score(X)
        y = np.asarray(labels, dtype=np.float64)

        def objective(theta: NDArray[np.float64]) -> float:
            a, b = theta
            logits = a * z + b
            return float(np.mean(np.logaddexp(0.0, logits) - y * logits))

        res = minimize(objective, x0=np.array([1.0, 0.0]), method="BFGS")
        self.a_, self.b_ = float(res.x[0]), float(res.x[1])
        return self

    def transform(self, X: NDArray | list) -> NDArray[np.float64]:
        if self.a_ is None or self.b_ is None:
            raise RuntimeError("call fit() before transform()")
        z = self._to_score(X)
        return expit(self.a_ * z + self.b_)

    def fit_transform(self, X, labels) -> NDArray[np.float64]:
        return self.fit(X, labels).transform(X)
