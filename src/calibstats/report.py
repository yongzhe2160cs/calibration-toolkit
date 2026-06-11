"""One-call calibration report: every metric with a shared bootstrap CI."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .bootstrap import CIResult, bootstrap_metrics
from .metrics import (
    brier_decomposition,
    brier_score,
    calibration_error,
    nll,
)

__all__ = ["CalibrationReport", "calibration_report"]


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    n_bins: int
    strategy: str
    metrics: dict[str, CIResult]
    brier_components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "n_bins": self.n_bins,
            "strategy": self.strategy,
            "metrics": {
                name: {
                    "estimate": ci.estimate,
                    "low": ci.low,
                    "high": ci.high,
                    "se": ci.se,
                }
                for name, ci in self.metrics.items()
            },
            "brier_components": self.brier_components,
        }

    def __str__(self) -> str:
        lines = [
            f"Calibration report  (n={self.n}, {self.n_bins} {self.strategy} bins)",
            "-" * 58,
            f"{'metric':<16}{'estimate':>10}{'95% CI':>22}",
            "-" * 58,
        ]
        for name, ci in self.metrics.items():
            ci_str = f"[{ci.low:.4f}, {ci.high:.4f}]"
            lines.append(f"{name:<16}{ci.estimate:>10.4f}{ci_str:>22}")
        if self.brier_components:
            lines.append("-" * 58)
            lines.append("Brier decomposition (cal - res + unc = brier):")
            bc = self.brier_components
            lines.append(
                f"  calibration={bc['calibration']:.4f}  resolution={bc['resolution']:.4f}"
                f"  uncertainty={bc['uncertainty']:.4f}"
            )
        return "\n".join(lines)


def calibration_report(
    probs: NDArray | list,
    labels: NDArray | list,
    *,
    n_bins: int = 15,
    strategy: str = "uniform",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> CalibrationReport:
    """Full calibration picture: ECE, ACE, MCE, debiased ECE, Brier, NLL — each
    with a bootstrap CI computed on a shared set of resamples — plus the Brier
    decomposition.
    """
    labels = np.asarray(labels)
    statistics = {
        "ece": lambda p, y: calibration_error(p, y, n_bins=n_bins, strategy="uniform"),
        "ace": lambda p, y: calibration_error(p, y, n_bins=n_bins, strategy="quantile"),
        "mce": lambda p, y: calibration_error(
            p, y, n_bins=n_bins, strategy="uniform", norm="max"
        ),
        "debiased_ece": lambda p, y: calibration_error(
            p, y, n_bins=n_bins, strategy=strategy, norm="l2", debias=True
        ),
        "brier": brier_score,
        "nll": nll,
    }
    metrics = bootstrap_metrics(
        probs, labels, statistics, n_boot=n_boot, alpha=alpha, seed=seed
    )
    components = brier_decomposition(probs, labels, n_bins=n_bins, strategy=strategy)
    return CalibrationReport(
        n=int(labels.shape[0]),
        n_bins=n_bins,
        strategy=strategy,
        metrics=metrics,
        brier_components=components,
    )
