# Special-function accuracy

!!! summary "In short"
    Functions such as `exp`, `log`, `lgamma`, `digamma` and `erf` are reimplemented in Mojo
    so they can run 8 values at a time. Measured against 40-digit reference values on up to
    10 million points each, `exp`, `log`, `log1p`, `expm1` and `erf` are within 1 unit in the
    last place of a float64 (the best a float64 can usually do), `erfc` and `erfcx` within 2,
    and `lgamma` and `digamma` within 4, which is comparable to the system math library.

## Method

<div class="ds-conditions" markdown>
Each function is compiled through the `MOJO_ND` backend, so both the SIMD lanes and the scalar
tail run, and evaluated on the grids listed. Error in ulp = |a - b| / spacing(b). Typ = median,
Max = maximum over the grid.

References:

- A 40-digit Python `Decimal` implementation (`bench/hiprec_ref.py`) for gammaln, psi and erfc.
  It uses recurrence plus Stirling / asymptotic series with exact Bernoulli numbers,
  reflection with Decimal sin/cos, and the erfc continued fraction.
- numpy or SciPy elsewhere.

The last column gives SciPy's own error against the high-precision reference, where one exists.
Command: `pixi run accuracy`; raw data in `bench/phase4_accuracy.json`.
</div>

## Vectorized exp, log, log1p, expm1, lgamma

These are the default implementations in generated code (`pytensor_mojo.mojo_math`; see
[Concepts](concepts.md#transcendentals)). Each function was evaluated on 10M points from wide
random and edge-case sets, through the generated SIMD code, against the 40-digit `Decimal`
reference. Command: `pixi run python bench/phase7_accuracy.py`; raw data in
`bench/phase7_accuracy.json`.

<div class="ds-spec" markdown>

--8<-- "accuracy7_spec.md"

</div>

<div class="ds-conditions" markdown>
Mean and Max are in ulp of the correctly rounded result. "Within 0.5 ulp" is the fraction of
points that are correctly rounded. The edge-case sets are:

- reduction boundaries (exp at (k + 1/2) ln 2);
- arguments near sqrt(2) and sqrt(2)/2 for log and log1p;
- expm1's branch boundaries;
- subnormal inputs;
- the overflow and underflow thresholds;
- the zeros of lgamma at 1 and 2;
- the boundaries 0.75, 3 and 12 between lgamma's pieces.
</div>

## Vectorized psi, erf, erfc, erfcx

Also the defaults in generated code (`pytensor_mojo.mojo_math`). Same method: 10M points per
function through the generated SIMD code, against 40-digit `Decimal` references
(`bench/hiprec_ref.py`: erf by its Taylor series below 3 and the Laplace continued fraction
above; psi by recurrence, the asymptotic series and reflection). Command:
`pixi run python bench/phase10_accuracy.py`; raw data in `bench/phase10_accuracy.json`.

<div class="ds-spec" markdown>

--8<-- "accuracy10_spec.md"

</div>

<div class="ds-conditions" markdown>
- **erfc's deep tail** includes subnormal results (x up to 27.3); there ulp means the subnormal
  spacing, and the relative error is not meaningful.
- **psi at negative x** is bounded in relative terms only. Near the zeros of psi between the
  poles the result is a difference of terms of size 1/distance-to-pole, and the rounding of
  `1 - x` alone limits it; the per-lane implementation this replaces has its worst case at the
  same points, with max relative error 1.4e-10 on this set against 1.2e-10 here
  (`bench/phase10_psi_negative_libm.json`).
</div>

## Bessel I, trigamma, polygamma, gamma, exp2, erfinv, erfcinv

Added for issues #19 and #21. Same method, with 200k points per function (`pixi run python
bench/special_fns_accuracy.py`; raw data in `bench/special_fns_accuracy.json`) against 40-digit
`Decimal` references in `bench/hiprec_ref.py`: Bessel I by its Taylor series (all terms
positive) up to |x| = 60 and the asymptotic series above; trigamma and polygamma by direct
sums with an Euler-Maclaurin or asymptotic tail and exact Bernoulli numbers; erfinv and erfcinv
by Newton's method on the `Decimal` erfc.

- **I0e, I1e, I0, I1** (`mojo_math`, vectorized): Taylor series in y = x^2/4 below |x| = 8,
  with the rounding of y corrected through the derivative; above it, sqrt(x) exp(-x) I_n(x) as
  a polynomial in 8/x fitted by `bench/fit_bessel.py`. The unscaled forms multiply by a scaled
  exp, so they stay finite up to their true overflow at |x| = 713.98. `Ive` takes a constant
  integer order in -2..2; order 2 is I0 - (2/x) I1 above 8.
- **trigamma** (vectorized): recurrence to x >= 12 summed in double-double, then the
  asymptotic series; reflection through an exactly reduced sin(pi x) for x <= 0.
- **polygamma(n, x)** (per lane): (-1)^(n+1) n! zeta(n + 1, x), terms summed with
  compensation up to x + K >= n + 21, then 12 Euler-Maclaurin terms.
- **erfinv, erfcinv** (vectorized): a series or asymptotic first guess and two or three Halley
  steps on the vectorized erf, erfc and erfcx.
- **gamma, exp2**: libm `tgamma` and `exp2` per lane.

<div class="ds-spec" markdown>

--8<-- "accuracy_sf_spec.md"

</div>

<div class="ds-conditions" markdown>
- **Negative arguments of trigamma, polygamma and gamma** are bounded in relative terms.
  polygamma(2, x) has zeros between its poles (next to the half-integers), where the sum of
  terms of both signs cancels: the worst point, x = -14.49999, is 1.1e-12 relative.
- **Ive order 2 at tiny x** underflows (x^2 / 8); the relative error there is not meaningful.
- **exp2 at very negative x** has subnormal results, so the relative error is not meaningful.
- **SciPy differs** at a few edges: `i0(+-inf)` and `ive(n, x)` for x above about 1e300 are NaN
  in SciPy (here inf and 1 / sqrt(2 pi x)), `i0(713.9)` is inf in SciPy (here 1.648e308), and
  `erfcinv` of subnormal arguments is inf in SciPy (here up to 27.21).
</div>

## Incomplete gamma and beta

Added for issue #20: `GammaInc` (P), `GammaIncC` (Q) and `BetaInc` (I_x(a, b)), the CDFs
behind `pm.Censored` and `pm.Truncated` of gamma-, Poisson-, beta-, binomial-family and
Student-t likelihoods. 40k points per function over wide parameter ranges (`pixi run python
bench/incomplete_accuracy.py`; raw data in `bench/incomplete_accuracy.json`) against 60-digit
`Decimal` references in `bench/hiprec_ref.py` (power series and Legendre continued fraction for
P and Q, the Lentz continued fraction for I_x; more digits for tiny parameters, where 1 - P
cancels). SciPy's error on the same points is shown for comparison.

- **P, Q** (`mojo_incomplete`, per lane): SciPy's Cephes `igam` / `igamc` branch layout,
  without Temme's asymptotic expansion: the power series of P, the continued fraction of Q,
  and for x <= 1.1 Cephes' small-x series of Q with lgamma(1 + a) from its Taylor series in
  zeta values. The prefactor x^a e^-x / Gamma(a) is formed with Stirling's remainder and
  log1pmx for a >= 7 (and by pow in the far lower tail), so it does not cancel for large a.
- **I_x(a, b)** (per lane): the Cephes power series for b x <= 1; for a, b > 1 the continued
  fraction BFRAC of DiDonato and Morris (as Boost's `ibeta_fraction2`), with a y - b x formed by
  FMA from the exact x and 1 - x; otherwise Cephes' two continued fractions. The prefactor
  x^a (1 - x)^b / B(a, b) uses Stirling's remainder and log1pmx (pow in the far tails), or pow
  and libm `tgamma` for parameters below 7. Of x and 1 - x, the kernel always uses the exact one.
- **Gradients**: PyTensor builds d/da and d/db as `ScalarLoop` ops (series and continued
  fractions, its own algorithm), which the code generator emits as per-lane while loops, so
  they match PyTensor's own values; d/dx is ordinary elementwise code.

<div class="ds-spec" markdown>

--8<-- "accuracy_inc_spec.md"

</div>

<div class="ds-conditions" markdown>
- **Far tails.** Where the result is tiny the error grows like |ln result| eps: the exponent
  of x^a e^-x (or x^a (1 - x)^b) is a large number rounded to double before `exp`. The
  "result >= 1e-20" column excludes those points; SciPy's errors there are of the same size.
- **a above about 1e8 with x near a** (P, Q), or a and b above about 1e10 near the mean
  (I_x): the series and continued fractions would need more than their iteration cap, and the
  result is NaN rather than a wrong number. SciPy switches to an asymptotic expansion there
  (P(1e300, 1e300) = 0.5 in SciPy, NaN here).
- **SciPy differs** where it underflows early: `gammainc(1e-310, 0.5)` is 0 in SciPy (the
  exact value is about 1, which is returned here). SciPy's own maximum relative error is 1.0
  on some sets because it returns 0 for results near the bottom of the double range.
- **Not implemented**: the inverses `GammaIncInv`, `GammaIncCInv`, `BetaIncInv` (they appear
  in quantile functions and random draws, not in logp graphs); `missing_ops` reports them.
</div>

## All special functions

<div class="ds-spec" markdown>

--8<-- "accuracy_spec.md"

</div>

## Tolerances used by the tests

| Function | Test limit | Reason |
|---|---|---|
| exp, log, log1p, expm1 (vectorized) | 1 ulp | fdlibm algorithms, documented below 1 ulp; measured max 0.91 ulp over 10M points |
| lgamma, x > 0 (vectorized) | 4 ulp | Measured max 3.71 ulp over 10M points; the worst case is below x = 1, where x - 2 is not exact |
| libm-backed functions | 4 ulp | Documented libm accuracy |
| erfc, `PYTENSOR_MOJO_LIBM=1` | 6 ulp | macOS libm measured 5 ulp in the tail, (5, 26.5) |
| erf (vectorized) | 1 ulp | fdlibm s_erf pieces |
| erfc (vectorized) | 2 ulp | fdlibm pieces with the [-0.84, 1.25) rationals and the tail's exp and division compensated |
| psi, x > 0 (vectorized) | 4 ulp (Phase 10 subset); 20 ulp in the older Phase 4 grid test | Measured below 2 ulp over 10M points |
| erfcx (vectorized) | 2 ulp | Including large x |
| Negative arguments | 2e-13 relative | Condition number grows near the poles; grids stay at least 1e-3 from them |
| I0e, I1e, I0, I1 (vectorized) | 4 ulp | Measured max 3.46 ulp over 200k points each |
| Ive, order 2 | 5 ulp | Measured max 4.20 ulp; the I_2 Taylor series near x = 8 |
| trigamma, x > 0 (vectorized) | 3 ulp | Measured max 1.98 ulp; negative x: 2e-15 relative (measured 6.3e-16) |
| polygamma, x > 0 | 8 ulp | Measured max 4.88 ulp (order 5); negative x: 1e-11 relative (cancellation at the zeros, measured 1.1e-12) |
| gamma, exp2 (libm) | 4 ulp, 1 ulp | Measured max 3.39 ulp (gamma at negative x) and 0.51 ulp |
| erfinv, erfcinv (vectorized) | 3 ulp | Measured max 2.45 ulp |
| P, Q, I_x (incomplete gamma, beta) | 5e-15 to 4e-13 relative, per set | Set limits about 2x the 40k-point maxima; the 3e-13 and 4e-13 limits are for sets reaching results near 1e-250 (error ~ abs(ln result) eps) |

## Notes

- **SciPy's `gammaln` is not a usable reference near its zeros** (x = 1, 2). Its relative error
  there reaches about 3e-9 at |x - 1| < 1e-3 and 8.8e-4 at |x - 1| < 1e-9. libm `lgamma_r`,
  which PyTensor's C backend also uses, is correctly rounded there.
- **SciPy's `erfc` flushes x > 26.55 to 0**, where libm returns the correct subnormal values.
- **Gradients.** The gradients of gammaln, erf, erfc, expm1, log1mexp, sign and pow match the C
  backend at rtol 1e-12. The gradients of I0e, I0, I1, Ive (orders 0, 1), trigamma, polygamma,
  gamma, exp2, erfinv and erfcinv match PyTensor's Python (SciPy) implementations at rtol
  1e-12 (`tests/test_special_fns.py`). PyTensor's C `TriGamma` is only about 1e-9 accurate
  (a short asymptotic series from x = 5), so the trigamma tests compare against SciPy.
- **Incomplete gamma / beta gradients** (`tests/test_incomplete.py`) match PyTensor's Python
  backend (same `ScalarLoop` algorithms) at rtol 1e-12, except where PyTensor's own algorithm
  is less accurate than that: d/da of P and Q for large a (the series derivative cancels; both
  backends are about 1e-12 from an 80-digit finite difference) at 2e-11, and the beta
  gradients, whose loop stops at a relative change of 1e-12, at 1e-10.
