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

## Notes

- **SciPy's `gammaln` is not a usable reference near its zeros** (x = 1, 2). Its relative error
  there reaches about 3e-9 at |x - 1| < 1e-3 and 8.8e-4 at |x - 1| < 1e-9. libm `lgamma_r`,
  which PyTensor's C backend also uses, is correctly rounded there.
- **SciPy's `erfc` flushes x > 26.55 to 0**, where libm returns the correct subnormal values.
- **Gradients.** The gradients of gammaln, erf, erfc, expm1, log1mexp, sign and pow match the C
  backend at rtol 1e-12. `grad(psi)` needs trigamma, which is not implemented and raises a
  clear error.
