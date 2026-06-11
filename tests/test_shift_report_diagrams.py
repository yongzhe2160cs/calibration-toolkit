"""Shift comparison, report aggregation, and reliability-diagram data."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402
import numpy as np  # noqa: E402

import calibstats as cs  # noqa: E402


def test_compare_subgroups_returns_per_group_ci():
    good = cs.make_binary(4000, temperature=1.0, seed=0)
    bad = cs.make_binary(4000, temperature=2.5, seed=1)
    res = cs.compare_subgroups(
        {"good": (good.probs, good.labels), "bad": (bad.probs, bad.labels)},
        n_boot=300,
    )
    by_name = {r.name: r for r in res}
    assert by_name["bad"].ece.estimate > by_name["good"].ece.estimate
    assert by_name["good"].n == 4000


def test_ece_difference_test_detects_real_gap():
    good = cs.make_binary(5000, temperature=1.0, seed=2)
    bad = cs.make_binary(5000, temperature=2.5, seed=3)
    t = cs.ece_difference_test(good.probs, good.labels, bad.probs, bad.labels, n_boot=400, seed=0)
    # good has lower ECE -> diff negative, significant
    assert t.diff < 0
    assert t.p_value < 0.05


def test_ece_difference_test_no_gap_is_not_significant():
    a = cs.make_binary(4000, temperature=1.0, seed=4)
    b = cs.make_binary(4000, temperature=1.0, seed=5)
    t = cs.ece_difference_test(a.probs, a.labels, b.probs, b.labels, n_boot=400, seed=0)
    assert t.p_value > 0.05


def test_paired_test_pre_post_recalibration():
    d = cs.make_binary(8000, temperature=2.5, seed=6)
    ts = cs.TemperatureScaler(input="probs").fit(d.probs, d.labels)
    after = ts.transform(d.probs)
    t = cs.ece_difference_test(d.probs, d.labels, after, d.labels, paired=True, n_boot=400, seed=0)
    assert t.paired
    assert t.diff > 0  # before worse than after
    assert t.p_value < 0.05


def test_calibration_report_fields():
    d = cs.make_binary(3000, temperature=2.0, seed=7)
    rep = cs.calibration_report(d.probs, d.labels, n_boot=300)
    assert rep.n == 3000
    for key in ("ece", "ace", "mce", "debiased_ece", "brier", "nll"):
        assert key in rep.metrics
        assert rep.metrics[key].low <= rep.metrics[key].estimate <= rep.metrics[key].high
    assert "calibration" in rep.brier_components
    assert isinstance(str(rep), str)
    assert "ece" in rep.to_dict()["metrics"]


def test_reliability_data_bins():
    d = cs.make_binary(5000, temperature=2.0, seed=8)
    rd = cs.reliability_data(d.probs, d.labels, n_bins=10)
    assert rd.counts.sum() == 5000
    assert np.all(rd.acc_low <= rd.accuracy + 1e-9)
    assert np.all(rd.accuracy <= rd.acc_high + 1e-9)


def test_reliability_diagram_returns_axes():
    d = cs.make_binary(2000, temperature=2.0, seed=9)
    ax = cs.reliability_diagram(d.probs, d.labels, n_bins=10)
    assert ax is not None
    import matplotlib.pyplot as plt

    plt.close("all")
