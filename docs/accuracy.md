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

## Bessel J and K

Added for issue #19: `J0`, `J1`, `Jv` (constant integer order, |n| <= 50) and `Kve`
(exp(x) K_v(x), constant integer or half-integer order, |v| <= 50; `pt.kv` is built from it).
100k points per function (`pixi run python bench/bessel_jk_accuracy.py`; raw data in
`bench/bessel_jk_accuracy.json`) against 40-digit `Decimal` references in
`bench/hiprec_bessel.py`: the Taylor series of J_n carried with enough extra digits for its
cancellation, Hankel's asymptotic expansion where its smallest term is below 1e-48 (cos and
sin reduced with 500 digits of pi, so x up to 1e300 is exact), the logarithmic series of K0 and
K1 below x = 30 and the asymptotic series above, and for higher orders K's upward recurrence or
the closed form of half-integer orders. SciPy's error on the same points is in the last column.

**Error unit.** Kve is in ulp of the result. J oscillates: past its turning point (|x| > 8
for J0 and J1, |x| > |n| for J_n) the kernels, like SciPy's, are accurate to a few ulp of the
envelope sqrt(2 / (pi |x|)), not of J itself, whose relative error grows next to each zero.
There the unit is ulp of max(|J|, sqrt(2 / (pi |x|))); elsewhere ulp of |J|. So the rows near
the first two zeros of J0 and J1 are relative errors (SciPy's 1e16 ulp there is its relative
error, about 1 ulp of the envelope).

- **J0, J1** (`mojo_bessel`, vectorized): Taylor series in x^2/4 below |x| = 1; to |x| = 8 the
  first five zeros are factored out, J0(x) = prod (x^2 - j^2) R0(x^2/64), each factor one FMA
  against a double-double j^2, and R0, R1 fitted by `bench/fit_bessel_jk.py`; above 8,
  Hankel's P and Q fitted in 8/x, with libm sin and cos per lane.
- **Jv** (per lane, except orders 0 and +-1): the power series for |x| <= 2; upward
  recurrence from J0, J1 for |x| >= |n|; in between the continued fraction for J_{n-1} / J_n
  (length found by Lentz's method, then summed from the tail), backward recurrence and
  normalization by J0 or J1 (Cephes `jn`). The recurrences lose accuracy in proportion to the
  order, up to 37 ulp at |n| = 50 next to the turning point x = 50 (SciPy: 474 ulp).
- **Kve** (vectorized): K0e and K1e by their logarithmic series (with the I0, I1 Taylor
  kernels) below 1 and sqrt(x) exp(x) K_n(x) fitted in (x - 1)/3 on (1, 4] and in 4/x above;
  higher orders by the upward recurrence K_{u+1} = K_{u-1} + (2u/x) K_u from K0, K1 or from
  K_1/2 = sqrt(pi/2x) and K_3/2 = (1 + 1/x) K_1/2. All terms are positive, so the recurrence
  is stable, but it rounds once per step: 29 ulp at order 49.5.
- **Not planned**: `Jv` of non-integer order (Jv of half-integer order, the spherical Bessel
  functions, would need its own kernels), `Kve` of orders that are neither integers nor
  half-integers, `Ive` beyond the integers -2..2, and orders computed at run time. All are
  reported by `missing_ops`.

<div class="ds-spec" markdown>

--8<-- "accuracy_bjk_spec.md"

</div>

<div class="ds-conditions" markdown>
- **SciPy differs** where it overflows or gives up early: `kve(v, x)` is NaN above x = 2^30
  (about 1.07e9) in SciPy (here sqrt(pi / 2x)), `kve(0, 1e-310)` is inf in SciPy (here 713.92), and
  `jv(n, x)` for integer n >= 2 and x above about 1e15 is wrong in SciPy (its "1e16 ulp" rows).
  `j0`, `j1` and `jv` at +-inf are 0 here and NaN in SciPy.
</div>

## Incomplete gamma and beta

Added for issue #20: `GammaInc` (P), `GammaIncC` (Q) and `BetaInc` (I_x(a, b)), the CDFs
behind `pm.Censored` and `pm.Truncated` of gamma-, Poisson-, beta-, binomial-family and
Student-t likelihoods. 40k points per function over wide parameter ranges (`pixi run python
bench/incomplete_accuracy.py`; raw data in `bench/incomplete_accuracy.json`) against 60-digit
`Decimal` references in `bench/hiprec_ref.py` (power series and Legendre continued fraction for
P and Q, the Lentz continued fraction for I_x; more digits for tiny parameters, where 1 - P
cancels). SciPy's error on the same points is shown for comparison.

- **P, Q** use a uniform expansion for a ≥ 1e7. For smaller a the kernels follow
  SciPy's Cephes `igam` / `igamc` branch layout. They use the power series of P, the
  continued fraction of Q, and for x <= 1.1 the small-x series of Q with lgamma(1 + a)
  from its Taylor series in zeta values. The prefactor x^a e^-x / Gamma(a) is
  formed with Stirling's remainder and
  log1pmx for a >= 7 (and by pow in the far lower tail), so it does not cancel for large a.
- **I_x(a, b)** uses the uniform expansion when both shapes are at least 1e7. Below
  that threshold the kernel uses the Cephes power series for b x <= 1, the BFRAC
  continued fraction of DiDonato and Morris for a, b > 1, or one of the two Cephes
  continued fractions for smaller shapes. BFRAC computes a y − b x with FMA. The prefactor
  x^a (1 - x)^b / B(a, b) uses Stirling's remainder and log1pmx (pow in the far tails), or pow
  and libm `tgamma` for parameters below 7. Of x and 1 - x, the kernel always uses the exact one.
- **Large shapes.** A change of variables turns each density into a Gaussian
  times a smooth factor. For gamma the new coordinate is the signed square root
  of `2 (x − a − a log(x/a))`. For beta, with m = a / (a + b), it is the signed
  square root of `2 (a log(m/x) + b log((1−m)/(1−x)))`. Both are negative below
  the mean. The kernels expand the smooth factor through degree six, integrate
  each term by parts and evaluate the smaller tail directly with `erfc`.
  The beta kernel retains the rounding error of a + b when forming (a + b)x − a.
  At a = 1e20 and b = 2e20, for instance, the nearest float64 to 1/3 lies enough below
  the mean to give a CDF of 0.49999972877654963.
- **Gradients.** PyTensor builds d/da and d/db as `ScalarLoop` ops. The code generator
  emits per-lane while loops for these derivatives and ordinary elementwise code for
  d/dx. The uniform expansion applies only to values. PyTensor's parameter derivatives
  retain their own convergence and precision limits.

<div class="ds-spec" markdown>

--8<-- "accuracy_inc_spec.md"

</div>

<div class="ds-conditions" markdown>
- **Far tails.** Where the result is tiny the error grows like |ln result| eps: the exponent
  of x^a e^-x (or x^a (1 - x)^b) is a large number rounded to double before `exp`. The
  "result >= 1e-20" column excludes those points; SciPy's errors there are of the same size.
- **Large shapes.** `tests/test_incomplete.py::test_large_gamma_and_beta` checks
  the expansion against 70-digit quadrature, including tails down to 2.9e−253.
  The central cases require 4e−15 relative accuracy and the tails 5e−13. Where the
  distribution becomes narrower than a float64 spacing, the tests check the mean
  and its neighbors directly, up to a = 1e300 for gamma and a = b = 1e308 for beta.
  These cases previously exceeded the iteration caps and returned NaN.
- **SciPy differs** where it underflows early: `gammainc(1e-310, 0.5)` is 0 in SciPy (the
  exact value is about 1, which is returned here). SciPy's own maximum relative error is 1.0
  on some sets because it returns 0 for results near the bottom of the double range.
- **Not implemented**: the inverses `GammaIncInv`, `GammaIncCInv`, `BetaIncInv` (they appear
  in quantile functions and random draws, not in logp graphs); `missing_ops` reports them.
</div>

## Owen's T and the Gauss hypergeometric function

The CPU kernels for `Owens_t` and `Hyp2F1` use Patefield–Tandy and Cephes as their
starting points. The table compares 20,000 Owen's T values and 28,947 values of
2F1(a, b; c; z) to Decimal references in `bench/hiprec_ref.py`. Run
`pixi run python bench/owens_hyp_accuracy.py` to regenerate
`bench/owens_hyp_accuracy.json`. The reference calculations agree with mpmath to
1e-17 or better on spot checks.

- **T(h, a) reference**: tanh-sinh quadrature at 45 digits of
  exp(-h^2/2) / (2 pi) [int_0^min(a, 1) exp(-h^2 x^2 / 2) / (1 + x^2) dx + int_(1/a)^1
  exp(-h^2 / (2 y^2)) / (1 + y^2) dy], split where the integrands turn over. The integrands are
  positive, so results down to 1e-300 keep their relative accuracy.
- **2F1 reference**: the defining series at 50 digits plus the digits lost to cancellation
  between terms, after Pfaff's transformation (1 - z)^-a 2F1(a, c - b; c; z / (z - 1)) for
  z < 0, so the series argument is always in [0, 1).
- **Owen's T** (`vowens_t`): Patefield and Tandy's algorithm (SciPy's `owens_t`, from
  Boost): T1-T4 series, the 13-point Gauss rule T5 or the closed form T6, chosen by a table on
  (h, a) after reducing to 0 <= a <= 1. erf and erfc are the vectorized kernels above.
- **2F1** (`vhyp2f1`) uses a compensated series where ordinary transformations
  can lose digits ([#84](https://github.com/ian-flores/pytensor-mojo/issues/84)).
  For positive z with opposite signs of a and b or negative c, this is the defining
  series. For negative z it uses Pfaff's transformation with the smaller of a and b
  as the first parameter. This avoids the nearly cancelling gamma ratios when
  b − a is close to an integer. Each term and running sum retains a second float64
  for the rounding error, including the errors in c − b and z / (z − 1).
  For z < −2 the shorter 1/z series can return first when its error estimate is small.
- **Fallbacks.** The compensated route covers parameters of magnitude up to 24
  and z ≥ −250. It falls back after 100,000 terms or when the largest term exceeds
  the sum in magnitude by more than 1e15. The other routes include the Cephes
  recurrences in a and c, Euler and Pfaff transformations, and expansions around
  z = 1. Long sums near 1 can cost substantially more than the short series.
- **Gradients.** PyTensor supplies closed forms for the Owen's T derivatives and
  d2F1/dz = (a b / c) 2F1(a + 1, b + 1; c + 1; z). The three parameter derivatives use
  a separate series. See [parameter gradient cancellation](#parameter-gradient-cancellation).

<div class="ds-spec" markdown>

--8<-- "accuracy_oh_spec.md"

</div>

<div class="ds-conditions" markdown>
- **Negative z.** On Apple Silicon, the maximum relative error over the 3,000 points
  in (−50, −1) with a and b in (−5, 5) fell from 5.4e-12 to 5.2e-15. The 2,000 points with
  integer or nearly integer b − a reached 9.6e-16. For the 2,000 wide-parameter points
  in the same z range the maximum was 1.5e-14.
- **Wide parameters.** For a and b in (−12, 12), c in (0, 12) and |z| < 1 the
  maximum fell from 5.7e-3 to 1.1e-14. For c in (−12, 0) it fell from 6.4e-11 to
  2.5e-16. These are maxima on the stated sets. Relative error can still be large
  near a zero or pole or when the series falls back.
- **Domain.** The real implementation returns infinity for z > 1 outside polynomial
  cases, at poles c = 0, −1, −2, … unless the series ends first, and at z = 1 when
  c − a − b ≤ 0 outside polynomial cases. It returns NaN for z = −∞.
</div>

### Parameter gradient cancellation

PyTensor's `Grad2F1Loop` differentiates the original power series. Consecutive
terms have ratio `z (a+k) (b+k) / ((c+k) (k+1))`. Near z = −1 the terms can
grow very large before decaying and alternate in sign. For (a, b, c, z) =
(3.87, 3.11, −7.72, −0.878), the absolute d/da terms sum to 6.35e18 times
the magnitude of the derivative. The 50-digit reference gives −2.884415811364158.
On macOS arm64, PyTensor 3.3.8 returned −2849.4 and the original Mojo loop
returned −3254.0. The transformed Mojo series returns −2.8844158113641574.

For negative z, Mojo differentiates Pfaff's identity with p = min(a, b),
q = c − max(a, b) and w = z / (z − 1). The series for
`(1 − z)^(-p) 2F1(p, q; c; w)` has 0 < w ≤ 1/2. Each term carries its three
derivatives and a second float64 for rounding errors. The product rule keeps
the derivative in q even if q is a negative integer and the value series
terminates. The derivative in c includes both the q and c contributions.

[Issue #94](https://github.com/ian-flores/pytensor-mojo/issues/94) has a
reproducible grid of five (a, b) pairs, four c values and ten z values.
Run `pixi run python bench/hyp2f1_grad.py --check` to verify all 200 points.
The table shows the largest error divided by `max(1, abs(reference))`
across a, b and c against 50-digit central differences. At the 1e−6 threshold
PyTensor missed 46 points and Mojo missed none.

| z | PyTensor failures / 20 | Largest PyTensor error | Largest Mojo error |
|---:|---:|---:|---:|
| −0.970 | 12 | 3.68e28 | 2.08e−16 |
| −0.900 | 11 | 3.45e16 | 4.50e−16 |
| −0.878 | 9 | 1.09e15 | 6.05e−16 |
| −0.800 | 7 | 1.92e9 | 2.69e−16 |
| −0.700 | 5 | 3.05e4 | 1.74e−16 |
| −0.500 | 2 | 3.79e−3 | 2.01e−16 |
| −0.300 | 0 | 5.41e−9 | 3.82e−16 |
| 0.400 | 0 | 1.98e−14 | 1.52e−14 |
| 0.800 | 0 | 1.35e−13 | 1.23e−13 |
| 0.900 | 0 | 4.68e−13 | 4.68e−13 |

**Cancellation guard.** A blanket rule for negative c would miss five failures
with positive c and reject many accurate derivatives. Instead the kernel compares
the largest term of each transformed derivative to `max(1, abs(derivative))`.
If the ratio exceeds 1e24, cancellation may consume 24 of the roughly 31 digits
available. For |z| < 1 the kernel retries that derivative using the original
series with compensated arithmetic. If neither series resolves the derivative
the kernel returns NaN for that derivative alone. For example, at (47, 60, −31.5,
−0.30) only the derivative in c passes. At (−57.4, −49.5, 34, −0.75) the retry
recovers all three.

Run `pixi run python bench/hyp2f1_grad.py --check --wide` for an additional
800 points with z in (−0.999, −0.01). The largest scaled error among returned
derivatives was 6.67e−10 on macOS arm64. Six points triggered the guard, all in
the widest set with parameters in (−64, 64). The check counts guarded points
separately and tests every finite derivative, including those alongside NaNs.

**Limits.** The transformed path applies to active nonterminating series with
−1 ≤ z < 0, finite parameters of magnitude at most 64 and no poles in c.
PyTensor determines the domain and which derivatives to compute. Outside this
range or when the transformed series overflows or fails to converge within
2,048 terms, the original loop runs and can still lose accuracy. Rounding in
the supplied log(abs(z)) and proximity to poles can also cost precision. The
guard estimates loss in the series and gives no uniform accuracy guarantee.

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
| J0, J1 (vectorized) | 7 ulp | Measured max 6.0 ulp over 100k points each; past \|x\| = 8 in ulp of the envelope sqrt(2 / (pi x)) |
| Jv, Kve | 6 to 45 ulp, by order | Grows with the order (recurrences): measured 7.7 (Jv order -3), 10.7 (order 10), 36.7 (order 50); Kve 3.9 (orders 0 to 2), 6.9 (7), 28.9 (49.5) |
| trigamma, x > 0 (vectorized) | 3 ulp | Measured max 1.98 ulp; negative x: 2e-15 relative (measured 6.3e-16) |
| polygamma, x > 0 | 8 ulp | Measured max 4.88 ulp (order 5); negative x: 1e-11 relative (cancellation at the zeros, measured 1.1e-12) |
| gamma, exp2 (libm) | 4 ulp, 1 ulp | Measured max 3.39 ulp (gamma at negative x) and 0.51 ulp |
| erfinv, erfcinv (vectorized) | 3 ulp | Measured max 2.45 ulp |
| P, Q, I_x (incomplete gamma, beta) | 5e-15 to 4e-13 relative, per set | Set limits about 2x the 40k-point maxima; the 3e-13 and 4e-13 limits are for sets reaching results near 1e-250 (error ~ abs(ln result) eps) |
| Owen's T, 2F1 | Per-set limits of 1e-15 to 2e-12 relative, including 1e-13 for the three 2F1 sets with z in (−50, −1). Also at most max(3× SciPy's error, 1e-13). | The wide random test checks points where the implementations disagree against 50-digit references. |

## Notes

- **SciPy's `gammaln` is not a usable reference near its zeros** (x = 1, 2). Its relative error
  there reaches about 3e-9 at |x - 1| < 1e-3 and 8.8e-4 at |x - 1| < 1e-9. libm `lgamma_r`,
  which PyTensor's C backend also uses, is correctly rounded there.
- **SciPy's `erfc` flushes x > 26.55 to 0**, where libm returns the correct subnormal values.
- **Gradients.** The gradients of gammaln, erf, erfc, expm1, log1mexp, sign and pow match the C
  backend at rtol 1e-12. The gradients of I0e, I0, I1, Ive (orders 0, 1), trigamma, polygamma,
  gamma, exp2, erfinv and erfcinv match PyTensor's Python (SciPy) implementations at rtol
  1e-12 (`tests/test_special_fns.py`); so do those of J0, J1, Jv and Kve (`tests/test_bessel_jk.py`,
  J with atol 1e-13 as both sides are accurate only to the envelope past the first zeros). The
  gradients with respect to the order are undefined in PyTensor, as here. PyTensor's C `TriGamma` is only about 1e-9 accurate
  (a short asymptotic series from x = 5), so the trigamma tests compare against SciPy.
- **Incomplete gamma / beta gradients** (`tests/test_incomplete.py`) match PyTensor's Python
  backend (same `ScalarLoop` algorithms) at rtol 1e-12, except where PyTensor's own algorithm
  is less accurate than that: d/da of P and Q for large a (the series derivative cancels; both
  backends are about 1e-12 from an 80-digit finite difference) at 2e-11, and the beta
  gradients, whose loop stops at a relative change of 1e-12, at 1e-10.
- **Owen's T and 2F1 gradients** (`tests/test_owens_hyp.py`) match the Python backend at
  rtol 1e−12 (Owen's T) and 1e−11 (2F1), or 1e−9 near z = 1. Near z = −1 the tests
  compare parameter derivatives against 50-digit central differences, including
  graphs where PyTensor prunes unused derivatives.
