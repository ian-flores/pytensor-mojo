# Limitations and roadmap

!!! summary "In short"
    pytensor-mojo is an experimental, single-maintainer project. It runs on Apple Silicon
    Macs and on Linux (x86-64 and ARM64). It compiles most continuous PyMC models (see
    [Will my model run?](reference/supported.md#will-my-model-run)), but not models that need
    boolean-mask indexing with a mask computed from model variables, eigen, SVD or QR
    decompositions, or discrete
    variables. Its sampler is nutpie's, so it shares nutpie's weaknesses, except on flat
    exponential tails, where a guard fixes nutpie's mass-matrix adaptation. The table below is the detailed
    list; the roadmap after it is what comes next. Every gap has a GitHub issue, collected in
    the [tracking issue #36](https://github.com/ian-flores/pytensor-mojo/issues/36).

## Current limitations

| Area | Limitation |
|---|---|
| Sampler | nuts-rs with nutpie's settings, diagonal or low-rank mass matrix; no dense mass matrix or normalizing-flow adaptation (not in nuts-rs 0.18.3 here), and the adaptation windows are fixed. The default (gradient-based) diagonal estimate fails on posteriors with flat exponential tails, such as the gallery's `survival_analysis` (R-hat 5.5; nutpie fails the same way). A guard on by default detects the blow-up and switches the affected chains to the draw-variance estimate (R-hat 1.007); it is a heuristic outside nuts-rs (a threshold of 1e6 on an impossible variance ratio), fires on 2 of the gallery's 203 sampled calls, and other degenerate adaptations may still exist. See [#29](https://github.com/ian-flores/pytensor-mojo/issues/29). |
| Platform | macOS on Apple Silicon, and Linux on x86-64 or ARM64 with glibc 2.34 or later. No Windows and no Intel Macs: Mojo has no compiler for them. |
| Shapes | Fused loops specialize on static dims, which PyMC models with constant data have. Runtime-shaped graphs use a generic path that does not fuse dots or scatters. |
| Linear algebra | No BLAS. Mat-vecs are fused into data loops where possible. Unfused `Dot` uses SIMD dot or axpy loops (scalar only for strided layouts); axis reductions are scalar loops. Float64 only, unblocked O(N^3) loops meant for small-to-moderate N (tested to N = 100): `Cholesky`, `SolveTriangular`, general `Solve` (`assume_a` gen / sym / pos; LU with partial pivoting, or Cholesky for pos), `CholeskySolve`, `MatrixInverse`, `Det`, `SLogDet` and `LUFactor`, with the gradients PyTensor builds for them, and `Blockwise` batch dims of all of these (plus `BatchedDot`). Singular input follows PyTensor where it returns a value (solve: NaN, det: 0, slogdet: (0, -inf)); `inv` of an exactly singular matrix is NaN where NumPy raises. `assume_a="sym"` uses pivoted LU of the mirrored triangle where scipy uses Bunch-Kaufman (same answer to rounding). No eigen, SVD, QR or tridiagonal / banded solves. With badly conditioned covariances (GP jitter 1e-6 to 1e-10) logp agrees with PyMC only to about cond(K) * eps, as two LAPACKs would. |
| Indexing | Fused gather and scatter are 1-D (`a[idx]`). N-d advanced indexing takes integer index arrays of any rank, 0-d included, broadcast together with full slices elsewhere (`W[i[:, None], i[None, :]]`, `x[idx, k]`, `X[i, :, j]`). Constant index arrays on every dim are flattened to a fused 1-D gather. Row gathers `x[idx]` are read in place, and row scatter-adds are fused with their Elemwise producer. Other patterns are unfused loops, and index arrays of rank > 1 need static shapes. A constant boolean mask (built from data, as in `x[~np.isnan(data)]`) becomes the integer indices of `np.nonzero(mask)` at compile time and then takes these paths, for get, set and inc. A mask computed from model variables (`x[x > 0]`) selects a data-dependent number of elements and is not supported. `set_subtensor` / `inc_subtensor` with basic indices need constant indices; slice bounds may also be integer expressions of shapes and int64 inputs. |
| Special functions | No inverses of the incomplete gamma and beta functions (`GammaIncInv`, `GammaIncCInv`, `BetaIncInv`: quantiles, not logp). Bessel functions need a constant order, and these are not planned: `Ive` with an order other than an integer in -2..2, `Jv` with a non-integer order or one beyond -50..50, `Kve` with an order that is not an integer or half-integer in -50..50, and any of them with an order computed at run time (`missing_ops` names them). Bessel I (`I0`, `I1`, `I0e`, `I1e`, `Ive`), J (`J0`, `J1`, `Jv`) and K (`Kve`, so also `pt.kv`) within those orders, trigamma, polygamma, gamma, erfinv, erfcinv and the regularized incomplete gamma and beta functions with their gradients are supported; the latter give NaN for parameters above about 1e8 near the mode (no asymptotic expansion). `Owens_t` and `Hyp2F1` (with `Grad2F1Loop`, its parameter gradient) follow SciPy's real-argument routines and their domain: 2F1 is inf for z > 1 outside the polynomial cases and at poles of c, as in SciPy; complex arguments are not planned. Their accuracy is SciPy's, up to about 1e-10 relative where its transformations cancel (see [accuracy](accuracy.md)). |
| Transcendentals | exp, log, log1p, expm1, lgamma (x > 0), psi, erf, erfc, erfcx, the Bessel I functions, J0, J1 (with per-lane libm sin and cos above 8), Kve, trigamma, erfinv and erfcinv are vectorized. pow, gamma, exp2, trig, hyperbolic and rounding functions are still per-lane libm calls, as are lgamma for x <= 0, `Jv` of orders other than 0 and +-1, polygamma, Owen's T, 2F1 and the incomplete gamma and beta functions (series and continued fractions whose length differs per lane). |
| Control flow | `Scan` needs float64 states. `n_steps` may be known only at run time if it is an integer expression of input shapes and int64 inputs (e.g. `x.shape[0]` or `n`), not if it is computed from float data. While-loops (`until`) work, outputs cut to the steps done as in PyTensor, and so do untraced sit-sot states (float64 only: a random generator carried through the loop is not supported). Large scan bodies (the RK4 ODE gradients) take a few seconds to compile: PyTensor's `local_greedy_distributor` rewrite is skipped inside Scan bodies, where it took most of the time. `IfElse` outputs must be float64 or bool scalars or float64 tensors, and a tensor output's two branch values must have the same runtime shape. |
| Data types | Computation is float64. Integer and bool data are packed as float64, which is exact for these values (integers below 2**53). Integer `%` and `//` by zero give 0, as NumPy, where PyTensor's C backend raises. Casting a float outside the target integer range is undefined, as in C. Outputs must be float64. |
| Python path | `MOJO_ND` through `pytensor.function` pays PyTensor's per-call overhead. Sampling should go through the C ABI. |
| Shapes (reshape) | `Reshape` needs a static target shape. |
| `pm.sample` compatibility | `sample()` takes `pm.sample`'s arguments ([Switch an existing call](getting-started.md#switch-an-existing-pmsample-call)), but there is no `pm.sample(nuts_sampler="mojo")` (PyMC 6.4 has no hook for new samplers), no progress bar, no warmup draws in the output, and `initvals` is one dict for all chains. |
| Coverage | 41 single-distribution census models (10 of them censored or truncated), four linear-algebra models (MvNormal, LKJ, two GPs), five benchmarked models, a 28-posterior posteriordb sweep ([results](benchmarks/posteriordb.md)), and 199 sampler calls from the PyMC example gallery ([results](benchmarks/gallery-census.md)). |

## Roadmap

1. **Special functions, done in rev 0.2.** gammaln, digamma, erf/erfc, log1mexp, pow, sign and
   others, with accuracy tests. Accurate vectorized exp, log, log1p, expm1 and lgamma
   followed, then psi, erf, erfc and erfcx (the normal CDF terms of `pm.Censored` and probit
   models), and the Bessel I functions, trigamma, polygamma, gamma, exp2, erfinv and erfcinv
   (`VonMises`, `Rice`), and the incomplete gamma and beta functions with their `ScalarLoop`
   gradients (`pm.Censored` / `pm.Truncated` of Gamma, Poisson, NegativeBinomial, Binomial,
   Beta and StudentT), and Owen's T and 2F1 with their gradients (#21). Next in this area: Temme's asymptotic expansions for very large
   parameters. Bessel J and K (constant integer orders, and half-integer orders of K) followed
   in #19; non-integer and run-time orders are not planned.
2. **posteriordb model sweep, first pass done.** 28 posteriors with reference draws; see
   [posteriordb sweep](benchmarks/posteriordb.md) for coverage, the missing-op ranking and
   speed against nutpie. Next: more hierarchical models (most posteriordb hierarchical
   posteriors have no reference draws).
3. **Linear algebra, second pass done.** Cholesky, triangular and general solves, inverse,
   determinants and diagonal ops, batched through `Blockwise`: MvNormal, LKJCholeskyCov, exact
   GPs and models using `pt.linalg.solve`, `inv`, `det` and `slogdet` compile. Next: a blocked or
   SIMD Cholesky and `Dot` for larger N, and eigen / SVD decompositions.
4. **Scan done.** Static-length scans and their gradients (ARMA, GARCH, HMM and ODE
   posteriors), lengths read at run time from shapes or integer inputs, while-loops and
   untraced states; large ODE bodies compile in seconds.
5. **Apple GPU many-chain sampler.** float32 batched logp + gradient across many chains. A first
   check gave about 1e-7 typical error, so the GPU suits massively parallel chains rather than
   single-chain NUTS.
6. **PyMC example gallery benchmark, correctness done.** All 151 notebooks classified, and
   184 of 199 sampler calls reproduce PyMC's posterior
   ([results](benchmarks/gallery-census.md)). Next: timing every notebook on an otherwise
   idle machine, against PyMC, nutpie and NumPyro.
7. **Sampler adaptation.** nuts-rs's gradient-based mass-matrix estimate blows up on flat
   exponential tails (`survival_analysis`, #29); a default guard in `mojo-nuts` now falls
   back to the draw-variance estimate there. Report upstream so the check can live in
   nuts-rs.
