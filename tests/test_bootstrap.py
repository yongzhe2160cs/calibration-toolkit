"""Bootstrap CI behavior: coverage of the point estimate, shrinkage with n."""

from __future__ import annotations

import calibstats as cs


def test_ci_brackets_point_estimate():
    d = cs.make_binary(3000, temperature=2.0, seed=0)
    ci = cs.bootstrap_ci(d.probs, d.labels, cs.ece, n_boot=500, seed=0)
    assert ci.low <= ci.estimate <= ci.high
    assert ci.high > ci.low


def test_ci_is_deterministic_with_seed():
    d = cs.make_binary(2000, temperature=1.5, seed=1)
    a = cs.bootstrap_ci(d.probs, d.labels, cs.ece, n_boot=300, seed=42)
    b = cs.bootstrap_ci(d.probs, d.labels, cs.ece, n_boot=300, seed=42)
    assert a.low == b.low and a.high == b.high


def test_ci_width_shrinks_with_more_data():
    narrow = cs.bootstrap_ci(*_xy(20000, seed=2), cs.ece, n_boot=400, seed=0)
    wide = cs.bootstrap_ci(*_xy(500, seed=2), cs.ece, n_boot=400, seed=0)
    assert (wide.high - wide.low) > (narrow.high - narrow.low)


def test_bootstrap_metrics_shares_resamples():
    d = cs.make_binary(2000, temperature=2.0, seed=3)
    out = cs.bootstrap_metrics(
        d.probs,
        d.labels,
        {"ece": cs.ece, "brier": cs.brier_score, "nll": cs.nll},
        n_boot=300,
        seed=0,
    )
    assert set(out) == {"ece", "brier", "nll"}
    for ci in out.values():
        assert ci.low <= ci.estimate <= ci.high
    # cross-check: single-call CI for ece matches the shared-resample one (same seed)
    single = cs.bootstrap_ci(d.probs, d.labels, cs.ece, n_boot=300, seed=0)
    assert single.low == out["ece"].low
    assert single.high == out["ece"].high


def test_multiclass_bootstrap_runs():
    probs, labels = cs.make_multiclass(2000, 4, temperature=2.0, seed=4)
    ci = cs.bootstrap_ci(probs, labels, cs.ece, n_boot=200, seed=0)
    assert ci.high >= ci.low


def _xy(n, seed):
    d = cs.make_binary(n, temperature=2.0, seed=seed)
    return d.probs, d.labels
