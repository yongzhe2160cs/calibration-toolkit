"""Reproduce the figures and numbers in STUDY.md.

Run with:  uv run python study/run_study.py

Everything is synthetic and seeded — no network, no PII. The synthetic
predictors have a *known* temperature, so we can compare estimator behavior
against ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import calibstats as cs
from calibstats.metrics import calibration_error

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
RESULTS: dict[str, object] = {}


def experiment_bias_vs_n() -> None:
    """ECE bias + CI width as a function of sample size, on a *perfectly
    calibrated* predictor (true ECE = 0). Any positive ECE is pure estimator
    bias + noise."""
    sizes = [100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    n_trials = 200
    plugin_mean, plugin_lo, plugin_hi = [], [], []
    debiased_mean = []
    for n in sizes:
        ece_vals, deb_vals = [], []
        for t in range(n_trials):
            d = cs.make_binary(n, temperature=1.0, seed=1000 * t + n)
            ece_vals.append(cs.ece(d.probs, d.labels, n_bins=15))
            deb_vals.append(calibration_error(d.probs, d.labels, n_bins=15, norm="l2", debias=True))
        ece_vals = np.array(ece_vals)
        plugin_mean.append(ece_vals.mean())
        plugin_lo.append(np.percentile(ece_vals, 5))
        plugin_hi.append(np.percentile(ece_vals, 95))
        debiased_mean.append(np.mean(deb_vals))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.fill_between(
        sizes,
        plugin_lo,
        plugin_hi,
        alpha=0.2,
        color="#4C72B0",
        label="plug-in ECE (5–95% over trials)",
    )
    ax.plot(sizes, plugin_mean, "o-", color="#4C72B0", label="plug-in ECE (mean)")
    ax.plot(sizes, debiased_mean, "s--", color="#C44E52", label="debiased l2 (mean)")
    ax.axhline(0.0, color="gray", lw=1, ls=":", label="true ECE = 0")
    ax.set_xscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("estimated calibration error")
    ax.set_title("ECE is biased upward on a perfectly calibrated model")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ece_bias_vs_n.png", dpi=130)
    plt.close(fig)

    RESULTS["bias_vs_n"] = {
        "sizes": sizes,
        "plugin_mean": [round(v, 4) for v in plugin_mean],
        "debiased_mean": [round(v, 4) for v in debiased_mean],
        "n_trials": n_trials,
    }


def experiment_ci_width_vs_n() -> None:
    """How fast does the bootstrap CI for ECE tighten with n? (Overconfident
    model, true miscalibration present.)"""
    sizes = [200, 500, 1000, 2000, 5000, 10000, 20000]
    widths, ests = [], []
    for n in sizes:
        d = cs.make_binary(n, temperature=2.0, seed=7)
        ci = cs.bootstrap_ci(d.probs, d.labels, cs.ece, n_boot=1000, seed=0)
        widths.append(ci.high - ci.low)
        ests.append(ci.estimate)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(sizes, widths, "o-", color="#55A868")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("95% CI width for ECE")
    ax.set_title("Bootstrap CI width shrinks ~ 1/sqrt(n)")
    # reference 1/sqrt(n) line anchored at first point
    ref = widths[0] * np.sqrt(sizes[0] / np.array(sizes, dtype=float))
    ax.plot(sizes, ref, "--", color="gray", lw=1, label="∝ 1/√n")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ci_width_vs_n.png", dpi=130)
    plt.close(fig)

    RESULTS["ci_width_vs_n"] = {
        "sizes": sizes,
        "ci_width": [round(w, 4) for w in widths],
    }


def experiment_temperature_fix() -> None:
    """Overconfident model, fixed by temperature scaling on a holdout. Report
    before/after with CIs and a paired significance test; draw both reliability
    diagrams."""
    d = cs.make_binary(20000, temperature=2.5, seed=11)
    cut = 10000
    cal = (d.probs[:cut], d.labels[:cut])  # fit split
    test = (d.probs[cut:], d.labels[cut:])  # eval split
    ts = cs.TemperatureScaler(input="probs").fit(*cal)
    after = ts.transform(test[0])

    before_ci = cs.bootstrap_ci(test[0], test[1], cs.ece, n_boot=1000, seed=0)
    after_ci = cs.bootstrap_ci(after, test[1], cs.ece, n_boot=1000, seed=0)
    diff = cs.ece_difference_test(
        test[0], test[1], after, test[1], paired=True, n_boot=1000, seed=0
    )

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6))
    cs.reliability_diagram(
        test[0],
        test[1],
        n_bins=15,
        ax=a1,
        title=f"Before  (ECE={before_ci.estimate:.3f})",
        show_hist=False,
    )
    cs.reliability_diagram(
        after,
        test[1],
        n_bins=15,
        ax=a2,
        title=f"After T={ts.temperature_:.2f}  (ECE={after_ci.estimate:.3f})",
        show_hist=False,
    )
    fig.suptitle("Temperature scaling restores calibration")
    fig.tight_layout()
    fig.savefig(FIG / "temperature_fix.png", dpi=130)
    plt.close(fig)

    RESULTS["temperature_fix"] = {
        "fitted_T": round(ts.temperature_, 3),
        "ece_before": str(before_ci),
        "ece_after": str(after_ci),
        "paired_test": str(diff),
        "nll_before": round(cs.nll(test[0], test[1]), 4),
        "nll_after": round(cs.nll(after, test[1]), 4),
    }


def experiment_subgroup_shift() -> None:
    """A model that is calibrated on one slice and overconfident on another:
    overall ECE hides it; the subgroup comparison + difference test surfaces
    it."""
    g_easy = cs.make_binary(6000, temperature=1.0, seed=21)
    g_hard = cs.make_binary(6000, temperature=2.5, seed=22)
    pooled_p = np.concatenate([g_easy.probs, g_hard.probs])
    pooled_y = np.concatenate([g_easy.labels, g_hard.labels])

    groups = cs.compare_subgroups(
        {"slice_A": (g_easy.probs, g_easy.labels), "slice_B": (g_hard.probs, g_hard.labels)},
        n_boot=1000,
    )
    test = cs.ece_difference_test(
        g_easy.probs, g_easy.labels, g_hard.probs, g_hard.labels, n_boot=1000, seed=0
    )
    RESULTS["subgroup_shift"] = {
        "pooled_ece": str(cs.bootstrap_ci(pooled_p, pooled_y, cs.ece, n_boot=1000, seed=0)),
        "per_group": {g.name: str(g.ece) for g in groups},
        "difference_test": str(test),
    }


def main() -> None:
    experiment_bias_vs_n()
    experiment_ci_width_vs_n()
    experiment_temperature_fix()
    experiment_subgroup_shift()
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(RESULTS, indent=2))
    print(json.dumps(RESULTS, indent=2))
    print(f"\nFigures written to {FIG}/")


if __name__ == "__main__":
    main()
