"""Recalibration: temperature recovery and ECE improvement on a holdout."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

import calibstats as cs


def _split(d, frac=0.5):
    n = len(d.labels)
    cut = int(n * frac)
    return (
        (d.probs[:cut], d.labels[:cut]),
        (d.probs[cut:], d.labels[cut:]),
    )


def test_temperature_recovers_known_value():
    # data with temperature=2 (overconfident) -> fitted T ~ 2
    d = cs.make_binary(20000, temperature=2.0, seed=0)
    ts = cs.TemperatureScaler(input="probs").fit(d.probs, d.labels)
    assert ts.temperature_ == pytest.approx(2.0, abs=0.2)


def test_temperature_of_calibrated_is_near_one():
    d = cs.make_binary(20000, temperature=1.0, seed=1)
    ts = cs.TemperatureScaler(input="probs").fit(d.probs, d.labels)
    assert ts.temperature_ == pytest.approx(1.0, abs=0.15)


def test_temperature_improves_ece_on_holdout():
    d = cs.make_binary(20000, temperature=2.5, seed=2)
    (xtr, ytr), (xte, yte) = _split(d)
    ts = cs.TemperatureScaler(input="probs").fit(xtr, ytr)
    before = cs.ece(xte, yte)
    after = cs.ece(ts.transform(xte), yte)
    assert after < before
    assert after < 0.05


def test_temperature_preserves_argmax_multiclass():
    probs, labels = cs.make_multiclass(5000, 5, temperature=2.0, seed=3)
    ts = cs.TemperatureScaler(input="probs").fit(probs, labels)
    scaled = ts.transform(probs)
    assert np.array_equal(probs.argmax(1), scaled.argmax(1))


def test_temperature_logits_input_matches_probs_input():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(4000, 4)) * 2.0
    labels = logits.argmax(1)  # arbitrary but valid labels
    from scipy.special import softmax

    probs = softmax(logits, axis=1)
    t_logits = cs.TemperatureScaler(input="logits").fit(logits, labels).temperature_
    t_probs = cs.TemperatureScaler(input="probs").fit(probs, labels).temperature_
    assert t_logits == pytest.approx(t_probs, rel=1e-3)


def test_platt_improves_calibration():
    d = cs.make_binary(20000, temperature=2.5, seed=4)
    (xtr, ytr), (xte, yte) = _split(d)
    ps = cs.PlattScaler(input="probs").fit(xtr, ytr)
    before = cs.ece(xte, yte)
    after = cs.ece(ps.transform(xte), yte)
    assert after < before


def test_platt_matches_sklearn_logistic_on_logit_feature():
    # PlattScaler fits sigmoid(a*logit(p)+b); sklearn LR on the same feature
    # should land on the same coefficients.
    d = cs.make_binary(8000, temperature=2.0, seed=5)
    z = np.log(np.clip(d.probs, 1e-12, 1 - 1e-12))
    z = z - np.log1p(-np.clip(d.probs, 1e-12, 1 - 1e-12))
    ps = cs.PlattScaler(input="probs").fit(d.probs, d.labels)
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(z.reshape(-1, 1), d.labels)
    assert ps.a_ == pytest.approx(float(lr.coef_[0, 0]), rel=0.05)
    assert ps.b_ == pytest.approx(float(lr.intercept_[0]), rel=0.05, abs=0.05)


def test_transform_before_fit_raises():
    ts = cs.TemperatureScaler()
    with pytest.raises(RuntimeError):
        ts.transform(np.array([0.5, 0.6]))
