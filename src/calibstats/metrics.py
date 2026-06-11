"""Calibration metrics.

Point estimators only — wrap any of these in :func:`calibstats.bootstrap_ci`
to attach a confidence interval, or use :func:`calibstats.calibration_report`
for the full picture at once.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ._core import EPS, bin_ids, bin_stats, to_confidence_accuracy

__all__ = [
    "calibration_error",
    "ece",
    "ace",
    "mce",
    "debiased_ece",
    "brier_score",
    "brier_decomposition",
    "nll",
]


def calibration_error(
    probs: NDArray | list,
    labels: NDArray | list,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    norm: str = "l1",
    debias: bool = False,
) -> float:
    """General binned calibration error.

    Parameters
    ----------
    n_bins, strategy
        Binning. ``strategy="uniform"`` (equal-width) is classic ECE;
        ``"quantile"`` (equal-mass) is the adaptive variant (ACE).
    norm
        ``"l1"`` → expected gap ``E|acc - conf|`` (ECE/ACE).
        ``"l2"`` → root mean squared gap.
        ``"max"`` → maximum gap (MCE).
    debias
        Only valid with ``norm="l2"``. Subtracts the per-bin sampling variance
        ``acc*(1-acc)/(n-1)`` from each squared gap, giving an approximately
        unbiased estimate of the *true* squared calibration error. The plug-in
        l2 (and l1) estimator is biased **upward**, especially for small bins;
        see ``STUDY.md``.
    """
    if debias and norm != "l2":
        raise ValueError("debias is only defined for norm='l2'")
    conf, acc = to_confidence_accuracy(probs, labels)
    ids, _ = bin_ids(conf, n_bins, strategy)
    counts, bin_conf, bin_acc = bin_stats(conf, acc, ids)
    n = conf.shape[0]
    weights = counts / n
    gap = np.abs(bin_acc - bin_conf)

    if norm == "l1":
        return float(np.sum(weights * gap))
    if norm == "max":
        return float(gap.max()) if gap.size else 0.0
    if norm == "l2":
        sq = gap**2
        if debias:
            with np.errstate(divide="ignore", invalid="ignore"):
                bias = np.where(counts > 1, bin_acc * (1.0 - bin_acc) / (counts - 1), 0.0)
            sq = sq - bias
        return float(np.sqrt(max(float(np.sum(weights * sq)), 0.0)))
    raise ValueError("norm must be 'l1', 'l2', or 'max'")


def ece(probs, labels, *, n_bins: int = 15) -> float:
    """Expected Calibration Error — equal-width bins, l1 (the classic metric)."""
    return calibration_error(probs, labels, n_bins=n_bins, strategy="uniform", norm="l1")


def ace(probs, labels, *, n_bins: int = 15) -> float:
    """Adaptive Calibration Error — equal-mass (quantile) bins, l1."""
    return calibration_error(probs, labels, n_bins=n_bins, strategy="quantile", norm="l1")


def mce(probs, labels, *, n_bins: int = 15) -> float:
    """Maximum Calibration Error — worst-bin gap, equal-width bins."""
    return calibration_error(probs, labels, n_bins=n_bins, strategy="uniform", norm="max")


def debiased_ece(probs, labels, *, n_bins: int = 15, strategy: str = "uniform") -> float:
    """Bias-corrected (l2) calibration error. See ``calibration_error(debias=True)``."""
    return calibration_error(
        probs, labels, n_bins=n_bins, strategy=strategy, norm="l2", debias=True
    )


def brier_score(probs: NDArray | list, labels: NDArray | list) -> float:
    """Brier score (mean squared error of probabilities).

    Binary (1-D): ``mean((p - y)**2)``.
    Multiclass (2-D): ``mean(sum_c (p_c - onehot_c)**2)`` — summed over classes,
    so the two-class 2-D form is twice the 1-D form. Lower is better.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    if probs.ndim == 1:
        y = labels.astype(np.float64)
        return float(np.mean((probs - y) ** 2))
    n, n_classes = probs.shape
    onehot = np.zeros_like(probs)
    onehot[np.arange(n), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def brier_decomposition(
    probs: NDArray | list,
    labels: NDArray | list,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> dict[str, float]:
    """Murphy decomposition of the (binned) Brier score on the top-label problem.

    Returns ``calibration``, ``refinement``, ``resolution``, ``uncertainty`` and
    the reconstructed ``brier`` satisfying the identity::

        brier = calibration - resolution + uncertainty
              = calibration + refinement          (refinement = uncertainty - resolution)

    * **calibration** (a.k.a. reliability) — mean squared gap between confidence
      and observed accuracy. Lower is better.
    * **resolution** — how far bin accuracies spread from the base rate. Higher
      is better.
    * **uncertainty** — irreducible variance of the outcome, ``p̄(1-p̄)``.
    """
    conf, acc = to_confidence_accuracy(probs, labels)
    ids, _ = bin_ids(conf, n_bins, strategy)
    counts, bin_conf, bin_acc = bin_stats(conf, acc, ids)
    n = conf.shape[0]
    weights = counts / n
    abar = float(acc.mean())

    calibration = float(np.sum(weights * (bin_conf - bin_acc) ** 2))
    resolution = float(np.sum(weights * (bin_acc - abar) ** 2))
    uncertainty = abar * (1.0 - abar)
    refinement = uncertainty - resolution
    brier = calibration - resolution + uncertainty
    return {
        "calibration": calibration,
        "refinement": refinement,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "brier": brier,
    }


def nll(probs: NDArray | list, labels: NDArray | list) -> float:
    """Negative log-likelihood (a.k.a. log loss), natural log, clipped."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    if probs.ndim == 1:
        p = np.clip(probs, EPS, 1.0 - EPS)
        y = labels.astype(np.float64)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    n = probs.shape[0]
    p = np.clip(probs[np.arange(n), labels], EPS, 1.0)
    return float(-np.mean(np.log(p)))
