"""Metric correctness — hand-computed cases and reference-library cross-checks."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, log_loss

import calibstats as cs
from calibstats.metrics import calibration_error


def test_ece_hand_computed():
    # Two equal-width bins. Bin [0,0.5): confs 0.1,0.3 (mean .2), labels 0,0 (acc 0)
    # Bin [0.5,1]: confs 0.7,0.9 (mean .8), labels 1,1 (acc 1)
    probs = np.array([0.1, 0.3, 0.7, 0.9])
    labels = np.array([0, 0, 1, 1])
    # gaps: |0-.2|=.2 (w .5), |1-.8|=.2 (w .5) -> ECE = .2
    assert cs.ece(probs, labels, n_bins=2) == pytest.approx(0.2)
    # MCE = max gap = .2
    assert cs.mce(probs, labels, n_bins=2) == pytest.approx(0.2)


def test_ece_perfect_calibration_is_low():
    d = cs.make_binary(20000, temperature=1.0, seed=0)
    assert cs.ece(d.probs, d.labels, n_bins=15) < 0.02


def test_overconfident_has_higher_ece_than_calibrated():
    cal = cs.make_binary(8000, temperature=1.0, seed=3)
    over = cs.make_binary(8000, temperature=2.5, seed=3)
    assert cs.ece(over.probs, over.labels) > cs.ece(cal.probs, cal.labels)


def test_ace_uses_equal_mass_bins():
    # ACE and ECE differ in binning but both small for calibrated data
    d = cs.make_binary(10000, temperature=1.0, seed=1)
    assert cs.ace(d.probs, d.labels) < 0.03
    assert cs.ace(d.probs, d.labels) != cs.ece(d.probs, d.labels)


def test_brier_matches_sklearn_binary():
    d = cs.make_binary(5000, temperature=1.8, seed=2)
    assert cs.brier_score(d.probs, d.labels) == pytest.approx(
        brier_score_loss(d.labels, d.probs), rel=1e-9
    )


def test_nll_matches_sklearn_binary():
    d = cs.make_binary(5000, temperature=1.8, seed=2)
    p = np.clip(d.probs, 1e-12, 1 - 1e-12)
    assert cs.nll(d.probs, d.labels) == pytest.approx(log_loss(d.labels, p), rel=1e-6)


def test_nll_matches_sklearn_multiclass():
    probs, labels = cs.make_multiclass(4000, 6, temperature=1.5, seed=4)
    assert cs.nll(probs, labels) == pytest.approx(
        log_loss(labels, probs, labels=list(range(6))), rel=1e-6
    )


def test_brier_decomposition_identity():
    # cal - res + unc must reconstruct the binned brier exactly
    d = cs.make_binary(6000, temperature=2.0, seed=5)
    comp = cs.brier_decomposition(d.probs, d.labels, n_bins=15)
    assert comp["brier"] == pytest.approx(
        comp["calibration"] - comp["resolution"] + comp["uncertainty"]
    )
    assert comp["refinement"] == pytest.approx(comp["uncertainty"] - comp["resolution"])
    # all non-negative components in range
    assert comp["calibration"] >= 0
    assert comp["resolution"] >= 0
    assert 0 <= comp["uncertainty"] <= 0.25


def test_binned_brier_close_to_raw_with_many_bins():
    # With fine bins the binned Brier approaches the raw Brier score
    d = cs.make_binary(8000, temperature=1.0, seed=6)
    raw = cs.brier_score(d.probs, d.labels)
    comp = cs.brier_decomposition(d.probs, d.labels, n_bins=50)
    assert comp["brier"] == pytest.approx(raw, abs=0.01)


def test_debiased_ece_reduces_bias_on_random_predictions():
    # Random probs on random labels => TRUE calibration error ~ 0.
    # The plug-in l2 estimate is biased upward; debiased should be smaller.
    rng = np.random.default_rng(0)
    n = 500
    probs = rng.uniform(size=n)
    labels = rng.integers(0, 2, size=n)  # independent of probs => calibrated-ish at 0.5? no
    # Make labels genuinely calibrated to probs:
    labels = (rng.uniform(size=n) < probs).astype(int)
    plugin = calibration_error(probs, labels, n_bins=15, norm="l2", debias=False)
    debiased = calibration_error(probs, labels, n_bins=15, norm="l2", debias=True)
    assert debiased <= plugin


def test_multiclass_top_label_ece():
    probs, labels = cs.make_multiclass(6000, 5, temperature=1.0, seed=7)
    # well-calibrated multiclass should have small top-label ECE
    assert cs.ece(probs, labels) < 0.04


def test_input_validation():
    with pytest.raises(ValueError):
        cs.ece(np.array([0.1, 1.2]), np.array([0, 1]))  # prob > 1
    with pytest.raises(ValueError):
        cs.ece(np.array([0.1, 0.9]), np.array([0, 2]))  # label not in {0,1}
    with pytest.raises(ValueError):
        cs.ece(np.array([0.1, 0.9, 0.5]), np.array([0, 1]))  # length mismatch


def test_debias_requires_l2():
    with pytest.raises(ValueError):
        calibration_error([0.1, 0.9], [0, 1], norm="l1", debias=True)
