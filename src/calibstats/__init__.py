"""calibstats — calibration metrics with bootstrap confidence intervals.

Most calibration reporting quotes a single ECE number. With finite data that
number carries both sampling noise and a binning bias, so on its own it is
nearly uninterpretable. ``calibstats`` reports every metric as
``estimate ± CI`` and ships a bias-corrected estimator, reliability diagrams
with bands, recalibration, and subgroup-shift significance tests.

Quick start
-----------
>>> import calibstats as cs
>>> data = cs.make_binary(2000, temperature=2.0, seed=0)  # overconfident
>>> rep = cs.calibration_report(data.probs, data.labels, n_boot=500)
>>> print(rep)                                   # doctest: +SKIP
"""

from __future__ import annotations

from ._core import to_confidence_accuracy
from .bootstrap import CIResult, bootstrap_ci, bootstrap_metrics
from .datasets import (
    SyntheticBinary,
    make_binary,
    make_multiclass,
    make_temperature_miscalibrated,
)
from .diagrams import ReliabilityBins, reliability_data, reliability_diagram
from .metrics import (
    ace,
    brier_decomposition,
    brier_score,
    calibration_error,
    debiased_ece,
    ece,
    mce,
    nll,
)
from .recalibration import PlattScaler, TemperatureScaler
from .report import CalibrationReport, calibration_report
from .shift import (
    DiffTest,
    SubgroupResult,
    compare_subgroups,
    ece_difference_test,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # metrics
    "calibration_error",
    "ece",
    "ace",
    "mce",
    "debiased_ece",
    "brier_score",
    "brier_decomposition",
    "nll",
    # uncertainty
    "CIResult",
    "bootstrap_ci",
    "bootstrap_metrics",
    # report
    "CalibrationReport",
    "calibration_report",
    # diagrams
    "ReliabilityBins",
    "reliability_data",
    "reliability_diagram",
    # recalibration
    "TemperatureScaler",
    "PlattScaler",
    # shift
    "DiffTest",
    "SubgroupResult",
    "compare_subgroups",
    "ece_difference_test",
    # datasets
    "SyntheticBinary",
    "make_binary",
    "make_multiclass",
    "make_temperature_miscalibrated",
    "to_confidence_accuracy",
]
