"""Synthetic predictors with *known* miscalibration, for tests and the study.

Everything here is generated from a seeded RNG — no network, no PII. The point
is to control the ground-truth calibration so estimators can be checked against
a known answer (e.g. a temperature-T predictor has a closed-form true ECE you
can approach with enough data).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, softmax

__all__ = ["SyntheticBinary", "make_binary", "make_temperature_miscalibrated", "make_multiclass"]


@dataclass(frozen=True)
class SyntheticBinary:
    probs: NDArray[np.float64]  # stated predicted P(y=1)
    labels: NDArray[np.intp]
    true_probs: NDArray[np.float64]  # ground-truth P(y=1) used to draw labels


def make_binary(
    n: int = 2000,
    *,
    temperature: float = 1.0,
    seed: int = 0,
) -> SyntheticBinary:
    """Binary predictor whose *stated* confidence is mis-scaled by a temperature.

    A latent logit ``z ~ N(0, 1.7^2)`` defines the true probability
    ``sigmoid(z)``; labels are drawn from it. The model then *states*
    ``sigmoid(z * temperature)``:

    * ``temperature == 1`` → perfectly calibrated.
    * ``temperature > 1``  → **overconfident** (logits inflated, probs pushed
      toward 0/1).
    * ``temperature < 1``  → **underconfident** (probs pulled toward 0.5).

    By construction, temperature scaling recovers ``T ≈ temperature`` and the
    corrected predictions are calibrated. This makes the parameter a *known*
    ground truth for tests and the study.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.7, size=n)
    true_p = expit(z)
    labels = (rng.uniform(size=n) < true_p).astype(np.intp)
    stated = expit(z * temperature)
    return SyntheticBinary(probs=stated, labels=labels, true_probs=true_p)


def make_temperature_miscalibrated(
    n: int = 2000, *, temperature: float = 2.0, seed: int = 0
) -> SyntheticBinary:
    """Alias of :func:`make_binary` that spells out the temperature argument."""
    return make_binary(n, temperature=temperature, seed=seed)


def make_multiclass(
    n: int = 3000,
    n_classes: int = 5,
    *,
    temperature: float = 1.0,
    spread: float = 1.5,
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Multiclass predictor with temperature-controlled (mis)calibration.

    Latent logits ``~ N(0, spread^2)`` give true class probabilities; labels are
    sampled from them; stated probabilities are ``softmax(logits * temperature)``
    (``temperature > 1`` → overconfident, mirroring :func:`make_binary`).
    Returns ``(probs, labels)``.
    """
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, spread, size=(n, n_classes))
    true_p = softmax(logits, axis=1)
    labels = np.array([rng.choice(n_classes, p=true_p[i]) for i in range(n)], dtype=np.intp)
    stated = softmax(logits * temperature, axis=1)
    return stated, labels
