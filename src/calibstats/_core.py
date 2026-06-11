"""Shared low-level helpers: input normalization and binning.

All public metrics reduce a prediction to a ``(confidence, accuracy)`` pair:

* **Binary** — ``probs`` is 1-D, the predicted probability of the positive
  class. ``confidence = probs`` and ``accuracy = label`` (in ``{0, 1}``). This
  yields the reliability curve of *predicted P(y=1)* vs *observed frequency*.
* **Multiclass** — ``probs`` is 2-D ``(n, n_classes)``. We use *top-label*
  (confidence) calibration: ``confidence = max_c probs`` and
  ``accuracy = 1[argmax == label]`` — the standard multiclass ECE setting.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

EPS = 1e-12


def to_confidence_accuracy(
    probs: NDArray[np.float64] | list,
    labels: NDArray | list,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduce predictions to a ``(confidence, accuracy)`` pair.

    Returns two 1-D float arrays of equal length. Raises ``ValueError`` on
    malformed input (out-of-range probabilities, non-binary binary labels,
    length mismatch).
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    if probs.ndim == 1:
        if labels.shape[0] != probs.shape[0]:
            raise ValueError("probs and labels must have the same length")
        if probs.min() < -1e-9 or probs.max() > 1 + 1e-9:
            raise ValueError("binary probabilities must lie in [0, 1]")
        uniq = set(np.unique(labels).tolist())
        if not uniq <= {0, 1}:
            raise ValueError("binary labels must be in {0, 1}")
        conf = np.clip(probs, 0.0, 1.0)
        acc = labels.astype(np.float64)
    elif probs.ndim == 2:
        if labels.shape[0] != probs.shape[0]:
            raise ValueError("probs and labels must have the same length")
        if np.any(probs < -1e-9):
            raise ValueError("probability vectors must be non-negative")
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        acc = (pred == labels).astype(np.float64)
    else:
        raise ValueError("probs must be 1-D (binary) or 2-D (multiclass)")
    return conf, acc


def bin_ids(
    confidence: NDArray[np.float64],
    n_bins: int,
    strategy: str,
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Assign each confidence to a bin.

    ``strategy="uniform"`` uses equal-width bins on ``[0, 1]`` (classic ECE).
    ``strategy="quantile"`` uses equal-mass bins (adaptive / ACE). With ties the
    number of effective bins may be smaller than ``n_bins``.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(confidence, qs))
        if edges.size < 2:  # all confidences identical
            edges = np.array([confidence.min(), confidence.min() + EPS])
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    # interior edges only; clip into [0, n_edges-2]
    ids = np.clip(np.digitize(confidence, edges[1:-1], right=False), 0, edges.size - 2)
    return ids.astype(np.intp), edges


def bin_stats(
    confidence: NDArray[np.float64],
    accuracy: NDArray[np.float64],
    ids: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.float64]]:
    """Per-bin ``(count, mean confidence, mean accuracy)`` for non-empty bins."""
    n_bins = int(ids.max()) + 1 if ids.size else 0
    counts = np.bincount(ids, minlength=n_bins).astype(np.intp)
    conf_sum = np.bincount(ids, weights=confidence, minlength=n_bins)
    acc_sum = np.bincount(ids, weights=accuracy, minlength=n_bins)
    nonempty = counts > 0
    counts_ne = counts[nonempty]
    return (
        counts_ne,
        conf_sum[nonempty] / counts_ne,
        acc_sum[nonempty] / counts_ne,
    )
