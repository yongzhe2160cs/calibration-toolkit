"""Reliability diagrams with confidence bands.

``matplotlib`` is an optional dependency (``pip install calibstats[viz]``). The
data helper :func:`reliability_data` has no plotting dependency, so you can feed
the bins into any plotting stack you like.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._core import bin_ids, bin_stats, to_confidence_accuracy

__all__ = ["ReliabilityBins", "reliability_data", "reliability_diagram"]

_Z95 = 1.959963984540054


def _wilson(k: NDArray[np.float64], n: NDArray[np.intp], z: float = _Z95):
    """Vectorized Wilson score interval for a binomial proportion."""
    n = n.astype(np.float64)
    phat = np.divide(k, n, out=np.full_like(k, np.nan), where=n > 0)
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    return center - half, center + half


@dataclass(frozen=True)
class ReliabilityBins:
    """Per-bin reliability data (non-empty bins only)."""

    counts: NDArray[np.intp]
    confidence: NDArray[np.float64]
    accuracy: NDArray[np.float64]
    acc_low: NDArray[np.float64]
    acc_high: NDArray[np.float64]


def reliability_data(
    probs: NDArray | list,
    labels: NDArray | list,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
) -> ReliabilityBins:
    """Compute reliability-diagram bins with per-bin Wilson 95% bands."""
    conf, acc = to_confidence_accuracy(probs, labels)
    ids, _ = bin_ids(conf, n_bins, strategy)
    counts, bin_conf, bin_acc = bin_stats(conf, acc, ids)
    k = np.round(bin_acc * counts)
    lo, hi = _wilson(k, counts)
    return ReliabilityBins(
        counts=counts,
        confidence=bin_conf,
        accuracy=bin_acc,
        acc_low=np.clip(lo, 0.0, 1.0),
        acc_high=np.clip(hi, 0.0, 1.0),
    )


def reliability_diagram(
    probs: NDArray | list,
    labels: NDArray | list,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    title: str | None = None,
    ax=None,
    show_hist: bool = True,
):
    """Plot a reliability diagram with Wilson confidence bands.

    Returns the matplotlib ``Axes``. Bars show observed accuracy per bin;
    vertical caps show the 95% Wilson interval; the dashed diagonal is perfect
    calibration; the optional lower strip shows the confidence histogram.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without viz extra
        raise ImportError(
            "reliability_diagram requires matplotlib. Install with: pip install calibstats[viz]"
        ) from exc

    data = reliability_data(probs, labels, n_bins=n_bins, strategy=strategy)
    from .metrics import ece as _ece

    ece_val = _ece(probs, labels, n_bins=n_bins)

    if ax is None:
        if show_hist:
            fig, (ax, ax_h) = plt.subplots(
                2, 1, figsize=(5, 6), height_ratios=[3, 1], sharex=True
            )
        else:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax_h = None
    else:
        ax_h = None

    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="perfect")
    width = 1.0 / max(n_bins, 1) * 0.9 if strategy == "uniform" else None
    yerr = np.vstack(
        [data.accuracy - data.acc_low, data.acc_high - data.accuracy]
    )
    if width is not None:
        ax.bar(
            data.confidence,
            data.accuracy,
            width=width,
            color="#4C72B0",
            edgecolor="white",
            alpha=0.85,
            label="observed",
        )
    ax.errorbar(
        data.confidence,
        data.accuracy,
        yerr=yerr,
        fmt="o",
        color="#C44E52",
        ecolor="#C44E52",
        capsize=3,
        markersize=4,
        label="acc ± 95% CI",
    )
    ax.set_ylabel("observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title or f"Reliability diagram (ECE = {ece_val:.3f})")

    if ax_h is not None:
        ax_h.bar(
            data.confidence,
            data.counts,
            width=(width or 0.02),
            color="#55A868",
            alpha=0.8,
        )
        ax_h.set_ylabel("count")
        ax_h.set_xlabel("predicted confidence")
    else:
        ax.set_xlabel("predicted confidence")

    return ax
