"""Calibration under distribution shift: compare across subgroups/slices.

A model can be well calibrated overall yet badly miscalibrated on a subgroup.
These helpers report per-group calibration *with* CIs and attach a significance
test to the ECE *difference*, so "group A looks worse" can be backed by evidence
rather than eyeballing two point estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .bootstrap import CIResult, bootstrap_ci
from .metrics import calibration_error

__all__ = ["SubgroupResult", "DiffTest", "compare_subgroups", "ece_difference_test"]


def _ece_stat(n_bins: int, strategy: str):
    def stat(p, y):  # noqa: ANN001
        return calibration_error(p, y, n_bins=n_bins, strategy=strategy, norm="l1")

    return stat


@dataclass(frozen=True)
class SubgroupResult:
    name: str
    n: int
    ece: CIResult


@dataclass(frozen=True)
class DiffTest:
    """Result of testing whether two groups' ECE differ."""

    ece_a: float
    ece_b: float
    diff: float  # ece_a - ece_b
    diff_ci: tuple[float, float]
    p_value: float
    paired: bool
    n_boot: int

    def __str__(self) -> str:
        lo, hi = self.diff_ci
        return (
            f"ECE(A)={self.ece_a:.4f}  ECE(B)={self.ece_b:.4f}  "
            f"Δ={self.diff:+.4f} [{lo:.4f}, {hi:.4f}]  p={self.p_value:.3g}"
            f"{' (paired)' if self.paired else ''}"
        )


def compare_subgroups(
    groups: dict[str, tuple[NDArray, NDArray]],
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[SubgroupResult]:
    """Per-group ECE with bootstrap CIs.

    ``groups`` maps a slice name to ``(probs, labels)``.
    """
    stat = _ece_stat(n_bins, strategy)
    results: list[SubgroupResult] = []
    for i, (name, (probs, labels)) in enumerate(groups.items()):
        ci = bootstrap_ci(probs, labels, stat, n_boot=n_boot, alpha=alpha, seed=seed + i)
        results.append(SubgroupResult(name=name, n=len(np.asarray(labels)), ece=ci))
    return results


def ece_difference_test(
    probs_a: NDArray | list,
    labels_a: NDArray | list,
    probs_b: NDArray | list,
    labels_b: NDArray | list,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    n_boot: int = 2000,
    alpha: float = 0.05,
    paired: bool = False,
    seed: int = 0,
) -> DiffTest:
    """Bootstrap test for ``ECE(A) - ECE(B) == 0``.

    ``paired=True`` is for the case where A and B score **the same** examples
    (e.g. two models, or pre/post recalibration on a shared holdout): both
    predictions are resampled with one shared index draw, which cancels the
    common sampling noise and gives a tighter, correct interval. It requires
    equal length and shared labels.

    The two-sided p-value is the usual bootstrap inversion:
    ``2 * min(P(Δ* <= 0), P(Δ* >= 0))``.
    """
    stat = _ece_stat(n_bins, strategy)
    pa, la = np.asarray(probs_a, dtype=np.float64), np.asarray(labels_a)
    pb, lb = np.asarray(probs_b, dtype=np.float64), np.asarray(labels_b)
    ece_a, ece_b = stat(pa, la), stat(pb, lb)
    point_diff = ece_a - ece_b
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_boot, dtype=np.float64)
    if paired:
        if pa.shape[0] != pb.shape[0]:
            raise ValueError("paired=True requires equal-length inputs")
        n = pa.shape[0]
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            diffs[i] = stat(pa[idx], la[idx]) - stat(pb[idx], lb[idx])
    else:
        na, nb = pa.shape[0], pb.shape[0]
        for i in range(n_boot):
            ia = rng.integers(0, na, na)
            ib = rng.integers(0, nb, nb)
            diffs[i] = stat(pa[ia], la[ia]) - stat(pb[ib], lb[ib])

    lo = float(np.percentile(diffs, 100 * alpha / 2))
    hi = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    frac_le = float(np.mean(diffs <= 0.0))
    frac_ge = float(np.mean(diffs >= 0.0))
    p_value = float(min(1.0, 2.0 * min(frac_le, frac_ge)))
    return DiffTest(
        ece_a=ece_a,
        ece_b=ece_b,
        diff=point_diff,
        diff_ci=(lo, hi),
        p_value=p_value,
        paired=paired,
        n_boot=n_boot,
    )
