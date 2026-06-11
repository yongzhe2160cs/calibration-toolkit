"""Bootstrap confidence intervals for any calibration statistic.

The headline feature of this toolkit: every metric can be reported as
``estimate ± CI`` rather than a single fragile number. ECE in particular has
both sampling noise *and* binning bias, so a bare point estimate badly
overstates how much you know.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["CIResult", "bootstrap_ci", "bootstrap_metrics"]

Statistic = Callable[[NDArray, NDArray], float]


@dataclass(frozen=True)
class CIResult:
    """A point estimate with a bootstrap confidence interval."""

    estimate: float
    low: float
    high: float
    se: float
    alpha: float
    n_boot: int
    distribution: NDArray[np.float64]

    @property
    def ci(self) -> tuple[float, float]:
        return (self.low, self.high)

    def __str__(self) -> str:
        conf = int(round((1 - self.alpha) * 100))
        return f"{self.estimate:.4f}  [{self.low:.4f}, {self.high:.4f}] ({conf}% CI)"


def _percentile_ci(
    estimate: float, dist: NDArray[np.float64], alpha: float, method: str
) -> tuple[float, float]:
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    if method == "percentile":
        return float(np.percentile(dist, lo_q)), float(np.percentile(dist, hi_q))
    if method == "basic":
        # pivotal: reflect the percentile interval about the point estimate
        p_lo = float(np.percentile(dist, lo_q))
        p_hi = float(np.percentile(dist, hi_q))
        return 2 * estimate - p_hi, 2 * estimate - p_lo
    raise ValueError("method must be 'percentile' or 'basic'")


def _resample_indices(n: int, n_boot: int, rng: np.random.Generator) -> NDArray[np.intp]:
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(
    probs: NDArray | list,
    labels: NDArray | list,
    statistic: Statistic,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    method: str = "percentile",
) -> CIResult:
    """Bootstrap CI for ``statistic(probs, labels)``.

    Resamples ``(prediction, label)`` pairs with replacement. Works for binary
    (1-D ``probs``) and multiclass (2-D ``probs``) alike — rows are resampled
    along the first axis.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    n = labels.shape[0]
    rng = np.random.default_rng(seed)
    estimate = float(statistic(probs, labels))

    idx = _resample_indices(n, n_boot, rng)
    dist = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sel = idx[b]
        dist[b] = statistic(probs[sel], labels[sel])

    low, high = _percentile_ci(estimate, dist, alpha, method)
    return CIResult(
        estimate=estimate,
        low=low,
        high=high,
        se=float(dist.std(ddof=1)),
        alpha=alpha,
        n_boot=n_boot,
        distribution=dist,
    )


def bootstrap_metrics(
    probs: NDArray | list,
    labels: NDArray | list,
    statistics: Mapping[str, Statistic],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    method: str = "percentile",
) -> dict[str, CIResult]:
    """Bootstrap CIs for several statistics sharing one set of resamples.

    More efficient and more *coherent* than calling :func:`bootstrap_ci`
    repeatedly: every metric is evaluated on the same resampled datasets, so
    their intervals are directly comparable.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    n = labels.shape[0]
    rng = np.random.default_rng(seed)

    estimates = {name: float(fn(probs, labels)) for name, fn in statistics.items()}
    dists = {name: np.empty(n_boot, dtype=np.float64) for name in statistics}

    idx = _resample_indices(n, n_boot, rng)
    for b in range(n_boot):
        sel = idx[b]
        ps, ls = probs[sel], labels[sel]
        for name, fn in statistics.items():
            dists[name][b] = fn(ps, ls)

    out: dict[str, CIResult] = {}
    for name in statistics:
        low, high = _percentile_ci(estimates[name], dists[name], alpha, method)
        out[name] = CIResult(
            estimate=estimates[name],
            low=low,
            high=high,
            se=float(dists[name].std(ddof=1)),
            alpha=alpha,
            n_boot=n_boot,
            distribution=dists[name],
        )
    return out
