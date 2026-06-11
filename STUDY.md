# A short study: why a bare ECE number lies to you

**TL;DR.** On a *perfectly calibrated* model (true ECE = 0), the standard
plug-in ECE estimator still reports **0.12 at n = 100** and **0.05 at n = 500** —
that is 100% bias, not signal. The bias decays only as data grows, and two
papers' headline ECEs are not comparable unless you know their sample sizes and
bin counts. This study quantifies the bias, shows the bootstrap CI shrinking as
`1/√n`, demonstrates a debiased estimator, and confirms that temperature scaling
removes a known miscalibration with a statistically significant improvement.

All data is synthetic and seeded (`study/run_study.py`), so the ground-truth
calibration is *known*. Reproduce with:

```bash
uv run python study/run_study.py   # writes study/figures/*.png and study/results.json
```

The synthetic predictor draws a latent logit `z ~ N(0, 1.7²)`, sets the true
probability to `σ(z)`, samples the label from it, and has the model *state*
`σ(z·T)`. `T = 1` is perfectly calibrated; `T > 1` is overconfident; `T < 1`
underconfident. Temperature scaling should recover `T`.

---

## 1. ECE is biased upward — badly, at small n

![ECE bias vs n](study/figures/ece_bias_vs_n.png)

We take a **perfectly calibrated** predictor (`T = 1`, true ECE = 0) and measure
the 15-bin equal-width ECE over 200 independent draws at each sample size.

| n | plug-in ECE (mean) | debiased l2 (mean) |
|------:|------:|------:|
| 100 | **0.120** | 0.042 |
| 200 | 0.086 | 0.028 |
| 500 | 0.054 | 0.017 |
| 1000 | 0.038 | 0.011 |
| 2000 | 0.028 | 0.010 |
| 5000 | 0.018 | 0.005 |
| 10000 | 0.012 | 0.004 |
| 20000 | 0.009 | 0.002 |

The true answer is **0**. The plug-in estimator reports a sizeable positive
number that only slowly washes out. Why: each bin estimates `|acc − conf|` from a
handful of points, and the absolute value of a noisy quantity is biased away from
zero (`E|X| ≥ |E X|`). With 15 bins and n = 100 that is ~7 points per bin — almost
all noise. **Consequence:** an "ECE = 0.05" headline on a small eval set is
consistent with a *perfectly calibrated* model. Comparing ECEs across papers
without matching n and bin count is meaningless.

The **debiased l2 estimator** (subtract each bin's sampling variance
`acc(1−acc)/(n−1)` from the squared gap before summing) cuts the bias by ~3×. It
is not a free lunch — it trades bias for variance and can read slightly negative
(clipped to 0) — but it is a far better default when you suspect good
calibration.

## 2. The bootstrap CI tells you how much to trust the number

![CI width vs n](study/figures/ci_width_vs_n.png)

For an overconfident model (`T = 2`), the bootstrap 95% CI for ECE narrows
along the expected `1/√n` rate:

| n | 95% CI width |
|------:|------:|
| 200 | 0.098 |
| 500 | 0.060 |
| 1000 | 0.044 |
| 2000 | 0.032 |
| 5000 | 0.020 |
| 10000 | 0.015 |
| 20000 | 0.011 |

At n = 200 the interval is ~0.10 wide — wider than many reported ECE *values*.
Reporting `ECE = 0.07` from 200 examples without the `± 0.05` is reporting noise
as a result. **This is the core argument for the toolkit:** every metric ships
with a CI so the reader can see the uncertainty instead of inferring precision
that isn't there.

> **An honest wrinkle.** Near ECE ≈ 0 the percentile CI can sit slightly *above*
> the point estimate (e.g. `0.008 [0.009, 0.020]` in §3). That is the same
> upward bias from §1 acting on the resamples, and it is a feature, not a glitch:
> when the interval refuses to touch zero from below, the estimator is telling
> you it cannot resolve "calibrated" from "slightly miscalibrated" at this n. Use
> the debiased estimator there.

## 3. Temperature scaling fixes a known miscalibration

![Temperature scaling](study/figures/temperature_fix.png)

An overconfident model (`T = 2.5`, n = 20000) is split 50/50; temperature scaling
is fit on the first half and evaluated on the second. Measured on the holdout:

- **Recovered temperature: T = 2.53** (ground truth 2.5 — recovered to 1%).
- **ECE before:** `0.127  [0.119, 0.135]`
- **ECE after:**  `0.008  [0.009, 0.020]`
- **NLL:** `0.646 → 0.503`
- **Paired difference test:** `Δ = +0.119  [0.103, 0.121],  p ≈ 0`

The reliability diagram goes from the classic overconfident S-curve (bars below
the diagonal — accuracy lags stated confidence) to hugging the diagonal. Because
"before" and "after" score the *same* holdout examples, we use the **paired**
bootstrap test, which cancels the shared sampling noise and gives a tighter,
correct interval on the improvement.

## 4. Calibration hides inside subgroups

A model can look fine overall and be badly miscalibrated on a slice. We pool a
well-calibrated slice A (`T = 1`) with an overconfident slice B (`T = 2.5`):

- **Pooled ECE:** `0.059  [0.054, 0.068]` — looks mediocre but unremarkable.
- **Slice A:** `0.021  [0.018, 0.035]`
- **Slice B:** `0.122  [0.114, 0.133]`
- **Difference test:** `Δ = −0.101  [−0.110, −0.083],  p ≈ 0`

The pooled number averages away a 6× calibration gap. The per-subgroup report
plus a significance test on the ECE *difference* is what surfaces it — eyeballing
two point estimates is not enough when each carries a CI.

---

## What this demonstrates

1. **ECE without n, bin count, and a CI is uninterpretable.** The same 0.05 means
   "perfectly calibrated" at n = 200 and "meaningfully off" at n = 20000.
2. **Bootstrap CIs are cheap and decisive.** A few hundred resamples turn a
   fragile point estimate into an honest interval.
3. **Bias is correctable.** A debiased l2 estimator materially reduces the
   small-sample inflation.
4. **Recalibration claims should be tested, not asserted.** The paired bootstrap
   test confirms temperature scaling's improvement is real, not resampling luck.

## Scope and honesty

These predictors are synthetic, which is a deliberate strength here: it gives a
*known* ground-truth calibration to check estimators against — impossible with
real labels. The estimators, CIs, decomposition, and recalibration are exactly
what you would run on real `(probability, label)` arrays. See the README's
"What real model probabilities would add" for what changes with real LLM/classifier
outputs (heavy-tailed confidence near 1.0, class imbalance, and genuine
distribution shift rather than a tuned temperature).
