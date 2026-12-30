# Changelog

All notable changes. Revisions follow the datasheet numbering used in the documentation.

## 0.2.0 (unreleased)

### Added

- Real symmetric eigendecomposition, singular value decomposition and blocked SIMD
  Cholesky on CPU. See `docs/guide/linear-algebra.md` for supported inputs.
- Direct trace collection for diagonal NUTS in the Mojo driver. The sampler skips
  warmup storage and retains the same seeded draws and sampler statistics.
- Faster trace conversion for small fits such as Eight Schools. The Python
  sampler accepts packed draws at 256 KiB and shares chain and draw indexes
  across sampler statistics. Raw results retain their list format (#67).
- Stable parameter derivatives for eligible negative arguments of 2F1 (#94) and
  uniform expansions for regularized gamma and beta at large shape parameters.
- Ten hierarchical radon models, independent CmdStan comparisons, per-posterior
  checkpoints and a resumable idle-machine benchmark queue for macOS.

- Experimental CPU sampling for models with continuous and finite discrete variables
  via `sample(model, discrete="gibbs")`. The guide also covers summing out labels
  with pymc-extras and recovering them from posterior draws (#107).
- `gpu_chains.sample_chains(..., datasets=...)` fits equal-shaped datasets together
  with separate warmup estimates for each dataset (#105).
- Single-thread wall times for 4,000 draws (#106), repeatable gallery and large-model
  timing, resumable comparisons with Stan and NumPyro, and a SIMD width and unroll
  sweep with disassembly. See `docs/reproduce.md` for the commands and the distinction
  between pilot results and idle-machine comparisons.

- One-command install: `pip install pytensor-mojo`. The package now depends on
  `mojo-compiler` from PyPI (Mojo 1.2 has wheels there), so pixi, conda and the Modular
  channel are no longer needed, and `./build_wheels.sh` (`pixi run wheels`) builds wheels
  with a ready-built `mojo-nuts` for macOS arm64 and Linux x86-64 and arm64, so Rust is not
  needed either. The compiler installed next to the running Python is now preferred over
  another `mojo` on `PATH`. A failed build caused by a missing C compiler says how to
  install one. New `gpu` extra for `sample(device="gpu")`.

- An sdist on PyPI next to the wheels, for machines no wheel fits. Building it checks the
  platform first (`_build_backend/`, a thin wrapper around maturin): on an Intel Mac,
  Windows, musl Linux or glibc older than 2.34, `pip install pytensor-mojo` now stops at once
  with a message that names the supported platforms, what it detected, and the Docker route,
  instead of "no matching distribution found". An x86-64 Python under Rosetta on an Apple
  silicon Mac is told to use an arm64 Python. CI builds the sdist, installs and samples
  from it on Linux, checks the message on Debian 11 (glibc 2.31), and publishes it from a
  `v*` tag with the wheels.
- A `Dockerfile` (Debian 12, Python 3.13) for the platforms the Mojo compiler does not
  support: `docker build -t pytensor-mojo .` installs the PyPI release, `--target local`
  the checkout. New docs page "Supported platforms and Docker" (`docs/platforms.md`).

- Python 3.13 and 3.14 are supported as well as 3.12 (#73).

- CI: the test suite runs on macOS arm64, Linux x86-64 and Linux arm64 for every pull
  request (#66), and a `wheels` workflow builds the three wheels, installs each into a clean
  environment on its own platform for each Python, samples a model with it
  (`ci/wheel_smoke.py`), runs the whole suite on Python 3.13 and 3.14, and publishes to PyPI
  from a `v*` tag only if all of that passed (#74).

- GPU sampling, both paths generated from the PyMC model (#56, #61). Experimental.
  `sample(model, device="gpu")` (`pytensor_mojo/gpucodegen.py`) moves a model's long data loops
  to the GPU: sums, group lookups `a[idx]` and `A[i, j]` with their scatter-add gradients,
  arrays stored per row (kept on the device between loops, copied back only when host code
  reads them) and parameters read per row. `gpu_chains.sample_chains(model)`
  (`pytensor_mojo/gpu_chains.py`) turns the whole logp-and-gradient function into a device
  function and runs HMC with one GPU thread per chain. `pytensor_mojo/gpu_math.py` holds the
  34 scalar functions kernels may call, in float32 and float64; `gpu/math_survey.py` checks
  each on the GPU against SciPy (NVIDIA float64 lacks `sin`, `cos`, `asin`, `acos` in
  `std.math` and has an inaccurate `tanh` and `log2`; the device versions do not). On an
  NVIDIA L4 with a million rows and 10,000 draws per chain, float32 is 6x to 20x faster than
  four CPU threads on eight regression and group-effect models; 4,096 chains of eight schools
  give 819,200 draws in 0.03 s after 0.04 s of warmup. Results and limits:
  `docs/benchmarks-full.md`, `docs/gpu.md`, `bench/gcp/gpu-l4/`.
- Launch benchmarks (`bench/launch_bench.py`, models in `bench/launch_models.py`): whole fits
  with compile time included, first run and later runs, against nutpie and PyMC; and three
  large models (Poisson and varying-intercept regressions with a million rows, a 50-region
  media mix model) with 10,000 draws, effective sample size, R-hat, Monte Carlo error and a
  check that the samplers agree. Results for an Apple M1 Pro and a Linux x86-64 server in
  `docs/benchmarks.md`.
- Owen's T and the Gauss hypergeometric function (#21): `Owens_t` and `Hyp2F1`
  (`pytensor_mojo/mojo_owens_hyp.py`, per-lane kernels), ports of SciPy's real-argument
  routines (Patefield-Tandy's T1-T6 as in Boost; Cephes `hyp2f1` with its transformations
  for z < -1/2, z > 0.9, z < -2 and integer c - a - b), so values, inf (z > 1, poles of c)
  and NaN match `scipy.special`. `Hyp2F1`'s parameter gradient, PyTensor's `Grad2F1Loop`
  (a `ScalarLoop`), compiles through the existing ScalarLoop support; gradients match the
  Python backend. Accuracy against new Decimal references (`bench/hiprec_ref.py`, checked
  against mpmath; `bench/owens_hyp_accuracy.py`, 20k points each): median relative error
  2e-16 to 1e-15, maximum 2.5e-13 for T and up to 1.7e-10 for 2F1 where its
  transformations cancel, the same as SciPy on the same points (`docs/accuracy.md`). A
  right-censored skew-normal (survival term through `owens_t`) and a Student-t censored
  through a hyp2f1 CDF match PyMC through the C ABI. Complex arguments are not planned.
- Installable package (#32): `pyproject.toml` (maturin, `bindings = "bin"`), so
  `pip install .` or a wheel from `maturin build --release` installs `pytensor_mojo` and the
  `mojo-nuts` sampler (into the environment's `bin/`). The Mojo compiler and the three
  platform wheels came later (first entry above). New `pytensor_mojo/_paths.py` finds things
  from an installed location as well as from a checkout:
  - `mojo`: new `PYTENSOR_MOJO_COMPILER`, then the running Python's environment (also the
    base env of a venv), then `PATH`. `MODULAR_HOME` is set for the build when unset;
  - `mojo-nuts`: `PYTENSOR_MOJO_SAMPLER`, `PATH`, the environment's `bin/`, then
    `sampler/target/release` in a checkout;
  - cache: `PYTENSOR_MOJO_CACHE`, `pytensor_mojo/__mojocache__` in a checkout (unchanged),
    otherwise `~/Library/Caches/pytensor-mojo` (or `$XDG_CACHE_HOME/pytensor-mojo`) instead of
    site-packages.

  Getting started and the README describe installing into your own pixi project.
- `sample()` takes `pm.sample`'s arguments ([#30](https://github.com/ian-flores/pytensor-mojo/issues/30)),
  so an existing `pm.sample(...)` call switches by changing the function: `random_seed`
  (`seed` stays as an alias), `var_names`, `initvals`, `idata_kwargs` (`log_likelihood`,
  `include_transformed`, `coords`, `dims`), `progressbar`, `quiet`,
  `compute_convergence_checks`, `nuts={...}` / `nuts_sampler_kwargs`, `max_treedepth`,
  `model=` (or the model context) and `draws` as the first positional argument. The result
  has the model's coords and dims, `observed_data` and `constant_data`, and
  `sampling_time` / `tuning_steps` on `posterior` and `sample_stats`; after sampling, PyMC's
  convergence checks log the usual divergence / R-hat / ESS warnings. Models with `pm.Data`
  are frozen before compiling (they failed before). Arguments with no counterpart are
  ignored with a warning (`step`, `n_init`, `mp_ctx`, ...) or rejected with a message
  (`return_inferencedata=False`, `discard_tuned_samples=False`, `trace`, `callback`,
  per-chain `initvals`). PyMC 6.4 has no extension point for `nuts_sampler`, so
  `pm.sample(nuts_sampler="mojo")` is not provided. Existing calls give the same draws:
  without a seed the seed is still 1.
- Full per-draw sampler statistics ([#31](https://github.com/ian-flores/pytensor-mojo/issues/31)).
  `mojo-nuts` writes the statistics nuts-rs already computes under `chains[i].stats`, and
  `sample()` / `raw_to_datatree` put them in `sample_stats` under `pm.sample`'s names and
  dtypes: `lp`, `energy`, `energy_error`, `max_energy_error`, `acceptance_rate`,
  `step_size`, `step_size_bar`, `tree_depth`, `reached_max_treedepth` and
  `index_in_trajectory`, next to `diverging` and `n_steps`. ArviZ's BFMI and energy plot
  work on the result.
- NUTS settings: `mojo-nuts --maxdepth N --max-energy-error X --mass-matrix diag|low-rank`
  and `sample(maxdepth=10, max_energy_error=1000.0, mass_matrix="diag" | "low_rank")`.
  `low_rank` uses nutpie's `LowRank` defaults (checked against nutpie like the diagonal
  ones). nuts-rs 0.18.3 has no dense mass matrix. The defaults are unchanged: a given seed
  gives the same draws as before.
- `mojo-nuts --mass-matrix draw` / `sample(mass_matrix="draw")`: diagonal mass matrix
  estimated from the draw variance, as PyMC and Stan do (nutpie's `adaptation="draw_diag"`),
  instead of nuts-rs's default `sqrt(var(draws) / var(gradients))`. The default estimate
  blows up on posteriors with flat exponential tails (log-scale rates under
  `Gamma(0.01, 0.01)` priors) and freezes the chains; on the gallery's `survival_analysis`
  max R-hat goes from 4.5 to 1.009 (PyMC 1.007). The default is unchanged (#29).
- Boolean-mask indexing with a constant mask, as in hand-written missing-data models
  (`x[~np.isnan(data)]`, `pt.set_subtensor(x[mask], v)`, 2-D masks, a mask on one axis):
  `fusion_rewrites.const_mask_to_index` turns the mask into the integer indices of
  `np.nonzero(mask)` before code generation, so the existing gather and scatter paths apply,
  gradients included. A mask computed from model variables (`x[x > 0]`) still raises, and
  `missing_ops()` now reports it as `AdvancedSubtensor[data-dependent bool mask]` (closes #24).
- Bessel J and K functions (issue #19): `J0`, `J1` (vectorized; Taylor series, five zeros
  factored out to |x| = 8, Hankel's P and Q above), `Jv` for a constant integer order in
  -50..50 (per lane: series, recurrences and Cephes' continued fraction), and `Kve` for a
  constant integer or half-integer order in -50..50 (vectorized; K0e, K1e kernels and the
  upward recurrence), so `pt.kv` works too. Gradients with respect to x match PyTensor's;
  with respect to the order they are undefined, as in PyTensor. Accuracy over 100k points per
  function against 40-digit `Decimal` references (`bench/bessel_jk_accuracy.py`,
  `bench/hiprec_bessel.py`): J0, J1 <= 6.0 ulp (relative next to the first two zeros, of the
  envelope past x = 8), Jv 7.7 ulp at order -3 to 36.7 at order 50 (SciPy: 474), Kve 3.9 ulp
  for orders 0 to 2 and 28.9 at order 49.5 (`docs/accuracy.md`). Non-integer orders of `Jv`,
  other orders of `Kve` and `Ive`, and orders computed at run time are not planned;
  `missing_ops` reports them.
- Elementwise ops from issue #22: `tan`, `sinh`, `cosh`, `arcsin`, `arccos`, `arctan`,
  `arctan2`, `arcsinh`, `arccosh`, `arctanh` (libm per lane); `round` (half to even and half
  away from zero) and `trunc`; `%` and `//` with PyTensor's C-backend semantics (result takes
  the sign of the divisor, floor division), exact on integers; bitwise `&`, `|`, `^`, `~` on
  integers in their own width, and `^` on bools; `Cast` inside an Elemwise. Integer `int64`
  inputs and scalars now work in Elemwise arithmetic (they are read as Int64 and converted to
  float64). `pm.VonMises` as a prior compiles (its circular transform needs `arctan2`), also
  with a free kappa now that the `I0e` Bessel function is supported (#19).
- `pt.sort` / `pt.argsort` (`SortOp`, `ArgSortOp`) along one axis (`axis=-1` and `axis=None`
  included), float64 or integer input, and the gradient of `sort` (closes #25). Each row is
  sorted by a stable merge sort with NaN last, so `sort` matches NumPy for every `kind` and
  `argsort` matches NumPy's stable order, which is also `"quicksort"`'s on rows without ties.
  Fused gathers and scatters read such computed (float64-stored) indices lane by lane.
- General linear algebra (issue #23): `pt.linalg.solve` (`assume_a` gen, sym and pos),
  `cho_solve`, `inv`, `det`, `slogdet` and `lu_factor` / `lu_solve`, with the gradients
  PyTensor builds for them (LU factor, triangular solves and a permutation gather). LU with
  partial pivoting in LAPACK `getf2` order; values and gradients match the C backend at rtol
  1e-12. Singular input gives what PyTensor gives (NaN solve, zero det, (0, -inf) slogdet),
  except `inv`, which is NaN where NumPy raises. `Blockwise` batch dims of all of these and
  of `Cholesky` / `SolveTriangular`, and `BatchedDot` (the batched Cholesky gradient), so
  `MvNormal` with a batch of covariances compiles. Four new models (a `det` Potential, a
  `solve` mean, a hand-written MvNormal with `slogdet`, a batched-covariance MvNormal) match
  PyMC at rtol 1e-10. The Cholesky is still unblocked.
- `IfElse` (`pytensor.ifelse.ifelse`, the lazy conditional) in generated code
  (`pytensor_mojo/ndcodegen_ifelse.py`). A scalar condition becomes a Mojo `if` / `else`, and
  only the taken branch is computed: work needed by one branch is emitted inside its block, work
  shared by both (or used elsewhere) before it, with nested conditionals handled the same way.
  It supports any number of outputs, float64 and bool scalar outputs and float64 tensor outputs,
  gradients (which contain IfElse), and IfElse inside `Scan` bodies. The fusion planner never
  merges loops across a branch boundary, and a `BranchFence` identity inserted before PyTensor's
  elemwise fusion keeps that pass from merging branch work into eager Composites. `missing_ops()`
  reports unsupported output dtypes, e.g. `IfElse[int64 output]`.
- Fused gathers and scatters:
  - advanced indexing with constant index arrays on every dim becomes a 1-D gather or
    scatter-add on a flattened view;
  - row gathers `x[idx]` are read in place by Elemwise loops;
  - an N-d Elemwise used only by a sum over its last axis, or only as a row
    `inc_subtensor` value, runs in one loop with that consumer.

  The gallery's probabilistic_matrix_factorization kernel is 3.9x faster (2.7x faster than
  numba), and GLM-discrete-choice goes from 0.79x to 0.92x of numba.
- Advanced indexing with several index arrays of any rank, 0-d included, broadcast together
  as in NumPy, for get, set and inc (`W[i[:, None], i[None, :]]`, `x[idx, k]`,
  `X[i, :, j]`). `all` over some axes. The gallery's MOGP-Coregion-Hadamard, CFA_SEM and
  GLM-discrete-choice models now compile and match PyMC.
- Sampler start from PyMC's initial point plus uniform(-1, 1) jitter, redrawn while logp is
  not finite, as in `pm.sample`'s `jitter+adapt_diag`. `mojo-nuts --init FILE.f64
  [--init-jitter J]`, and `pytensor_mojo.sample(init="jitter+adapt_diag" | "adapt_diag" |
  "uniform")`, where the default changes from uniform(-2, 2), which is kept as `"uniform"`.
  With it arma11 and lotka_volterra sample and match the posteriordb reference.
- `Reshape` with a static target shape: a zero-copy view of contiguous input, otherwise one
  copy. `fusion_rewrites.lift_reshape` moves it above elementwise chains so they stay fused.
  `missing_ops()` reports `Reshape[symbolic shape]`. This unblocks the gallery's
  factor_analysis and probabilistic_matrix_factorization models.
- `prod`: `CAReduce[Mul]` and `CAReduce[MulWithoutZeros]` (used in Prod's gradient).
- posteriordb ports can set `init` (accel_gp uses `"uniform"`) and `ref_mismatch` (one_comp,
  whose RK4 port differs from Stan's model; its full-sweep test is an expected failure).
- `Scan` while-loops and untraced sit-sot states (#26). A loop built with `until(cond)` breaks
  after the step whose condition holds, and its outputs are cut to the steps done exactly as
  `Scan.perform` does (ring buffers are rotated, not cut), so values and output shapes match
  the C backend; PyTensor's gradients of while-loops (the reverse scan over the steps done,
  zero-padded) compile and match too. Untraced sit-sot states (only the last value kept; PyTensor
  makes them from one-slot sit-sots when `scan__allow_output_prealloc` is off) are float64
  buffers overwritten every step; PyTensor cannot differentiate through them and neither can we.
  The steps done and the cut lengths are run-time Ints: buffers sized from them are allocated
  on the heap where needed (grown, reused across iterations, freed at the end of the call)
  instead of in the arena, and a graph output with such a shape is written into a buffer the
  caller sizes from an upper bound; the kernel reports the real shape, and returns status 3 if
  the buffer is too small so that `pytensor.function` retries once with the reported size.
  Fused `Composite`s mixing int size arithmetic with float outputs are now read as Int
  expressions for their integer outputs. `missing_ops()` no longer reports `Scan[while]` or
  `Scan[untraced_sit_sot]`; a non-float64 untraced state (a random generator) is reported as
  `Scan[untraced <type> state]`.
- `Scan` with a loop length known only at run time (#26): `n_steps` and buffer sizes may be
  any integer expression of input shapes and int64 scalar inputs (`x.shape[0]`, `n`,
  `min(1, n) + 1`), read when the kernel is called, and the gradient scans work the same way.
  Output shapes that depend on an int64 input are computed by the Python caller from the
  input's value. `Shape_i`, and int64 / bool scalar arithmetic over shapes (including the
  slice-length checks in gradients), are evaluated as Int expressions. `Subtensor` and
  `set_subtensor` / `inc_subtensor` take such run-time slice bounds and constant steps on
  run-time-length dims. `missing_ops()` now reports `Scan[n_steps from a computed value]`
  (a length computed from float data), `Alloc[size from a computed value]`,
  `Subtensor[symbolic index]` and similar instead of `Scan[dynamic n_steps]`.
- `Scan` in generated code (`pytensor_mojo/ndcodegen_scan.py`). The inner graph is emitted as
  the body of a Mojo loop by the same code generator, so every supported op works inside it.
  It supports static `n_steps` with float64 states and covers sequences, sit-sot, mit-sot,
  mit-mot (the reverse scans of gradients), nit-sot and non-sequences. Ring-buffer storage
  follows `Scan.perform`. While-loops, dynamic `n_steps`, untraced sit-sot and non-float64
  states raise, and `missing_ops()` reports each one by name, e.g. `Scan[dynamic n_steps]`.
  `missing_ops()` also looks inside the inner graphs.
- `Split` (constant sizes, as views) and `CAReduce[OR]` (`any` over all axes).
- `Join` along any constant axis of N-d inputs; it was previously limited to axis 0 of 1-D.
- Stepped `Subtensor` on dims whose length is known at codegen time but not in the type, such
  as Scan outputs.

- PyMC example gallery harness (`bench/gallery/`, `pixi run -e gallery gallery-pilot`): runs
  pinned pymc-examples notebooks headless with nbclient, intercepts `pm.sample` (and records
  `pm.sample_smc`, `pm.fit`, `nutpie.sample`), re-runs each NUTS call on PyMC, Mojo, nutpie,
  NumPyro and BlackJAX with the notebook's settings, checks logp/dlogp and posteriors, and
  writes JSON-lines records. Separate `gallery` pixi environment for the notebooks' packages.
- `pytensor_mojo.sample(..., target_accept=)` and `mojo-nuts --target-accept`.
- Gallery census (`harness.py --census`, `bench/gallery/census.py`). Every pymc-examples
  notebook and the PyMC docs core notebooks are run with the baselines only, and each gets a
  measured tier and a failure class. The census also gives the missing-op ranking and the
  Phase 3 time budget. The per-notebook tables are generated into the new
  "PyMC gallery census" docs page.
- Fusion through broadcast dims (`pytensor_mojo/fusion_rewrites.py`). Elemwise nodes on
  `(n, 1)` operands, which PyTensor produces after an ExpandDims, are rewritten to 1-D and
  re-fused, so `X^T ((y - mu) / sigma^2)` and `X @ (sqrt(spd) * z)` join the data loop. Kernel
  time drops 4.5x on posteriordb `diamonds`, 4.0x on `arK`, 3.3x on `blr` and 3.2x on
  `accel_gp`; no other posteriordb model changes.
- SIMD generic Dot fallback (dot over k, axpy over i or j); scalar loops only for strided
  layouts.
- Vectorized float64 `exp`, `log`, `log1p`, `expm1` and `lgamma` (x > 0) in generated code
  (`pytensor_mojo/mojo_math.py`, fdlibm algorithms plus a Chebyshev lgamma kernel). These are
  the default now, within 0.91 ulp (lgamma 3.71 ulp), measured over 10M points each with
  `bench/phase7_accuracy.py`. The kernel speedup is 1.3-1.6x on transcendental-heavy models,
  and sampling against nutpie improves from 1.7-2.5x to 2.1-3.2x on those models. Eight schools
  regresses slightly at 4 chains (0.86x, +12 ns per evaluation).
- `PYTENSOR_MOJO_LIBM=1`, which restores per-lane libm calls.
- Vectorized `psi`, `erf`, `erfc` and the new op `erfcx` in generated code
  (`pytensor_mojo/mojo_math.py`): fdlibm's erf/erfc pieces with a compensated erfc, a degree-24
  digamma kernel fitted in 40-digit Decimal (`bench/fit_psi.py`) with a double-double
  recurrence, and erfcx from a fitted polynomial on [0.25, 1.25] (`bench/fit_erfcx.py`) plus
  fdlibm's erfc rationals and an asymptotic series. Measured over 10M points each against
  40-digit references (`bench/phase10_accuracy.py`): erf 0.81 ulp, erfc 1.70 ulp including
  subnormal results, psi 1.92 ulp for x > 0 (was up to 15), erfcx 1.49 ulp; psi at negative x
  has max relative error 1.2e-10 on its set, against 1.4e-10 for the per-lane version. Kernel
  time is unchanged for Beta-Binomial and probit models (1.00x, 0.99x); `erfcx` makes
  `pm.Censored` normal likelihoods and normal `logcdf` compile (1.67x against per-lane libm).
  `PYTENSOR_MOJO_LIBM=1` restores the per-lane versions.
- Special functions in generated code:
  - gammaln (libm `lgamma_r`) and psi / digamma (own implementation);
  - erf, erfc, expm1, log1mexp, pow, sign, isinf, isnan, floor, ceil, log2, log10, tanh, sin,
    cos;
  - accuracy tests against 40-digit references.
- `All` (fused SIMD AND accumulator) and `MakeVector`.
- Op census over 14 likelihoods and 12 priors, plus `ndcodegen.missing_ops()`.
- Three more sampled models (robust StudentT regression, Poisson GLM, hierarchical
  Beta-Binomial), with posterior-match tests against nutpie.
- `pytensor_mojo.sample.sample()`: PyMC model to ArviZ `DataTree` in one call.
- `mojo-nuts`: `--help`, and per-draw `diverging` and `n_steps` in the output.
- Documentation site (MkDocs + Material) with generated reference tables and figures.
- `CONTRIBUTING.md` and this changelog.
- posteriordb coverage sweep (`bench/posteriordb/`): 28 hand-ported posteriors with reference
  draws, checked against PyMC, the reference posterior and nutpie; generated coverage and
  missing-op ranking tables; `tests/test_posteriordb.py`.
- Extension ops in `pytensor_mojo/ndcodegen_ext.py`: `IncSubtensor` / `SetSubtensor` with
  constant indices, stepped `Subtensor`, `CumOp`, `AllocEmpty`, `SpecifyShape`, max / min
  reductions, `All` over N-d bool arrays and the scalar op `Second`.
  `PYTENSOR_MOJO_NO_EXT=1` disables them.
- Linear algebra in `pytensor_mojo/ndcodegen_ext.py`, so MvNormal, LKJCholeskyCov and exact
  GPs compile: `Cholesky` (NaN factor for non-positive-definite input, as PyTensor),
  `SolveTriangular`, `ExtractDiag`, `AllocDiag`, N-d advanced get / set / inc indexing,
  inlined `OpFromGraph`, `DeepCopyOp` and the scalar op `Clip`. Tests against the C backend
  at rtol 1e-12 (`tests/test_linalg.py`) and four census models against PyMC and nutpie
  (`bench/phase9_linalg.py`, `tests/test_linalg_models.py`).
- posteriordb: both exact GPs now compile and match the reference (23 of 28 compile).
  `models.Port.rtol` documents a looser PyMC tolerance for ill-conditioned ports, and
  `sweep.py --merge` re-runs a subset without dropping the other results.
- Bessel and more special functions (#19, #21), all vectorized in `pytensor_mojo/mojo_math.py`
  unless noted, with 40-digit `Decimal` references (`bench/hiprec_ref.py`), an accuracy
  bench (`bench/special_fns_accuracy.py`, 200k points per function) and
  `tests/test_special_fns.py`:
  - `I0e`, `I1e` (PyMC's ops, used by `VonMises` and `Rice`), `I0`, `I1`, and `Ive` with a
    constant integer order in -2..2 (what `grad(I1)` and `grad(Ive)` need; other orders raise
    and are reported by `missing_ops`). Taylor series below |x| = 8, polynomials in 8/x fitted
    by `bench/fit_bessel.py` above; <= 3.5 ulp (Ive order 2: <= 4.2). `I0` / `I1` stay finite
    up to their overflow at |x| = 713.98, and `I0(+-inf)` is `inf` (SciPy gives NaN).
  - `TriGamma` (double-double recurrence, reflection for x <= 0) and `PolyGamma` (per lane,
    Hurwitz zeta with an Euler-Maclaurin tail), so `grad(psi)` and `grad(tri_gamma)` compile.
  - `Erfinv`, `Erfcinv`: Halley steps on the vectorized erf / erfc / erfcx, <= 2.5 ulp,
    including subnormal `erfcinv` arguments (SciPy returns inf below about 1e-308).
  - `Gamma` and `Exp2` through libm `tgamma` / `exp2` per lane.
  - `VonMises` (likelihood) and `Rice` (likelihood and prior) added to the Phase 4 census
    models; they match PyMC at rtol 1e-10. `VonMises` as a prior also needs `ArcTan2`.
  - Not planned for now: `Kve`, `J0`, `J1`, `Jv`, `Ive` with non-integer or non-constant
    order (`Owens_t` and `Hyp2F1` were added later, see #21 above).
- Regularized incomplete gamma and beta functions (#20): `GammaInc`, `GammaIncC` and
  `BetaInc` (`pytensor_mojo/mojo_incomplete.py`, per-lane kernels), and `ScalarLoop`, the op
  PyTensor builds their parameter gradients from, emitted as a per-lane while loop over its
  inner scalar graph (generic: any `ScalarLoop` whose inner ops are supported). Also scalar
  `Cast`, and int8/16/32 Elemwise outputs (loop step counts) stored in float64 lanes.
  `pm.Censored` and `pm.Truncated` of Gamma, Poisson, NegativeBinomial, Binomial, Beta and
  StudentT likelihoods now compile and match PyMC's logp and gradient at rtol 1e-10 (10 new
  census models). P and Q follow SciPy's Cephes branches and I_x uses DiDonato and Morris'
  BFRAC fraction for a, b > 1, with prefactors built from Stirling's remainder so they do not
  cancel for large parameters: 1e-15 to 4e-14 relative error over the bulk of wide parameter
  sets, up to 2.5e-13 in far tails (results near 1e-250), against 60-digit references
  (`bench/incomplete_accuracy.py`, `docs/accuracy.md`). Parameters above about 1e8 near the
  mode give NaN (no asymptotic expansion). The inverses (`GammaIncInv`, `GammaIncCInv`,
  `BetaIncInv`) are not planned for now: they appear in quantile functions, not in logp.

- Shapes known only at run time (#28). `compile_model_capi` and the GPU entry points now
  freeze `pm.Data` and mutable dims as `sample()` does, so models with data containers
  compile directly and keep the order of `model.value_vars`. `Reshape` takes a target that
  is an integer expression of shapes and int64 inputs (one `-1` allowed);
  `set_subtensor` / `inc_subtensor` take a scalar index of the same kind (`x[i]`, negative
  indices included, bounds-checked); advanced indexing takes index arrays of any rank with
  run-time shapes. Errors for shapes, reshape targets and indices computed from float data,
  and for free variables without a resolvable shape, now name the workaround. Mat-vecs and
  scatter-adds whose sizes are unknown at compile time use unfused loops
  (`tests/test_runtime_shapes.py`).

- Benchmark harness for more baselines (`bench/baselines/`, pixi environment `baselines`,
  #89): Stan programs for the benchmark models, each checked against the PyMC log density up
  to a constant (`tests/test_baselines_stan.py`), and a runner for pytensor-mojo, nutpie
  (numba and JAX), PyMC, NumPyro and CmdStan with BLAS threads at one or at the default.
  The eight-schools pilot appears in `docs/benchmarks-full.md`.

### Fixed

- `inc_subtensor(x[idx], v)` with a rank-2 index array of run-time shape scattered only the
  first column of `idx`, with no error (#28).
- `KeyError: MatrixTranspose.0` when a loop fused `X.T @ r` for a matrix `X` that is a
  function input, as in the gradient of `X @ b` (#86).
- `X @ b` with an inner dimension unknown at compile time no longer raises
  `runtime K in fused rowdot`; it uses the unfused mat-vec loop (#28).
- By default, `sample()` names the discrete parameters and suggests marginalization
  or the experimental Gibbs option for finite supports.
- The mass-matrix guard's `updates` count (in `return_raw=True` output and the sampler's
  summary line) no longer counts one extra update for each chain that fell back to the
  draw-based estimate.

- The compiled-model cache is keyed by the host CPU as well as the source. `mojo build`
  compiles for the processor it runs on, so a library built on one machine and loaded on
  another (a cache directory shared across a cluster, or a restored CI cache) could die with
  an illegal instruction. A library built for another processor is now never loaded; the
  model is compiled again.
- Compiled model libraries are named `lib<name>.so` on Linux, not `lib<name>.dylib`
  (#66, #33). One helper, `pytensor_mojo._paths.lib_name`, names them for the CPU and GPU
  code generators, `build.sh`, the tests, benchmarks and GPU scripts; the Rust test uses
  `std::env::consts::DLL_SUFFIX`. On Linux, `.dylib` files left in a cache by an older
  version are no longer looked up: each model is rebuilt once and the old files can be
  deleted.
- `mojo build` of an executable links on Linux in the pixi environment (#60). pytensor's
  conda package brings conda's gcc, which Mojo uses, and its glibc 2.28 sysroot lacked
  symbols Mojo's runtime needs. The Linux platforms now declare glibc 2.34 (Mojo's own
  minimum) and pin a 2.34 sysroot. Shared libraries, and pip installs, were never affected.
- Tests: the posterior comparisons with nutpie (`test_linalg_models`, `test_phase4_sampling`,
  `test_nuts`) no longer fail by chance (#77). Means are held to a limit corrected for the
  number of values compared, and a miss is retried once with a new seed for both samplers;
  the failure message names the processor.
- CI fetches the posteriordb data (37 MB, cached) before the tests, so
  `tests/test_posteriordb.py` runs on every platform instead of skipping (#66).
- The flat-tails test runs on every platform again (#64): the seed-dependent, ARM-only
  check of the unguarded collapse is replaced by Rust tests of the estimator and the guard
  on a constructed warmup window, with no sampling. The two flat-tail sampling tests take
  4 x 2000 draws so their mean and sd tolerances hold for any seed.

- The default mass-matrix adaptation no longer freezes on flat exponential tails (#29).
  nuts-rs's gradient-based diagonal estimate `sqrt(var(draws) / var(gradients))` blows up
  when a warmup window sees a constant gradient (log-scale rates under `Gamma(0.01, 0.01)`
  priors with no events). `mojo-nuts` now guards it: when an update from a window of 10 or
  more draws has a coordinate whose estimate exceeds its draw variance more than 1e6 times
  (it is at most 1x for any proper posterior), that chain uses the draw-variance estimate
  (nutpie's `draw_diag`) for the rest of warmup. The gallery's `survival_analysis` now passes
  (max R-hat 1.007, bulk ESS 731; PyMC 1.007 and 774; before 5.5 and 4), so 184 of 199
  gallery calls match PyMC. On a full gallery rerun (203 tier-A sampler calls) the guard
  fires on 2 (`survival_analysis`, and `putting_workflow` call 2, which stays a fail); on
  the other 201 the draws are bit-identical to the unguarded sampler's for the same inputs
  and seed. Sound windows reach a ratio of 3.1e4, hence the 1e6 threshold. The guard wraps nuts-rs's `Math`
  backend (`sampler/src/guard.rs`) instead of forking nuts-rs, whose adaptation strategies
  are private. `mojo-nuts --mass-matrix-guard RATIO|off` and
  `sample(mass_matrix_guard=1e6 | False)` set or disable it; the JSON result reports it under
  `mass_matrix_guard` and `sample_stats.attrs["mass_matrix_guard_fallback_chains"]` counts
  the chains that fell back. `mass_matrix="draw"` is unchanged.
- `pm.AR` as a latent (unobserved) variable failed with `cannot infer loop length` (#26). The
  cause was not a Scan (PyMC's AR logp is vectorized) but an Elemwise on a length-1 view typed
  `(?,)`, such as `-q[:1]`, whose only input was skipped as a broadcast dim. Latent AR models
  now compile and match PyMC's logp and gradient.
- A `Subtensor` slice bound that was a symbolic variable was read as "no bound" (`x[:n]` gave
  all of `x`). It is now an Int expression when it can be one, and raises otherwise.

- The gradient is now taken of the stabilized logp, as `pm.Model.dlogp` does
  (`rewrite_pregrad`). `log(softmax(x))` was differentiated as `(1/p) * dsoftmax`, which is
  NaN where a probability underflows to 0; GLM-discrete-choice now matches PyMC and samples
  (all 4 calls pass Phase 2).
- Posterior outputs are named from `model.named_vars`: a deterministic wrapping a named
  variable no longer collides with it after `freeze_dims_and_data` (15-Social_Networks).
- An index constant shared with a Reshape shape constant was packed as float64, and the
  Mojo build failed.
- A bool-mask index such as `x[x > 0]` went to the 1-D gather, which read the mask as integer
  indices and returned a wrong result silently. It is now reported by `missing_ops()` and
  raises.
- A sum of bool values (e.g. counting zeros) was added to a float64 accumulator without a
  cast, and the Mojo build failed.
- `missing_ops()` reported `All` over some axes, and gather / scatter with an N-d source or
  several index arrays, as supported, although code generation raised.
- A transformed value variable without a static type shape, such as the log value of
  `HalfStudentT(..., dims=...)`, no longer stops compilation. Its shape is taken from the
  model's initial point (`ndlinker.value_shapes`). Found by the gallery census on
  `pymc_overview`.
- A fused column-dot no longer emits an unbounded number of accumulators (cap at 64).
- A length-1 view such as `q[1:]` feeding a fused loop was read with stride 1 instead of
  being broadcast, which gave wrong logp and gradients silently (found by the posteriordb
  sweep on `nes_logit_model`).
- A computed buffer with an extent-1 dim (e.g. the `(1, n)` max inside `logsumexp(M, axis=0)`)
  kept a nonzero stride on that dim, so broadcasting it against `(m, n)` read out of bounds.
  `Codegen.c_strides` now gives extent-1 dims stride 0.
- `isnan` in generated code: Mojo's SIMD `.ne()` is an ordered comparison, so `x != x` was
  False for NaN. NaN tests now use the bit pattern.

### Changed

- Benchmarks on the x86-64 server show nutpie twice: with BLAS on one thread and with BLAS
  threads at their default (#90). nutpie's compiled function calls a threaded BLAS (Intel MKL
  from conda-forge) inside each chain, and with the default thread count it ran about 2.5
  times slower there. Against nutpie on one BLAS thread pytensor-mojo is about 3.5 times
  faster on the four regression-type models; the earlier 3.5 to 7.9 was against the default.
- Documentation site reorganized around using the package: a new guide to `sample()`
  (`docs/guide/sampling.md`: options, results, predictions, model comparison, saving, the
  compile cache), the troubleshooting page published, and a short benchmarks page with the
  full results in `docs/benchmarks-full.md`.
- The posteriordb data used by the tests and `bench/posteriordb/sweep.py --fetch` is pinned
  to stan-dev/posteriordb commit 91027f9 (`PINNED_SHA`) instead of the head of `master`.
- Compensated series improve real `Hyp2F1` values (#84). In the wide positive-c
  sample the maximum relative error fell from 5.7e-3 to 1.08e-14. The parameter
  gradient still follows PyTensor. `docs/accuracy.md` maps the separate gradient
  cancellation problem (#94).
- Generated code reads integer intermediates using the materialized buffer type.
  The release regression tests cover PyMC 6.5 and PyTensor 3.4 graph changes.
- N-d Elemwise loops (media mix models): an axis shorter than the SIMD width is processed 4
  and 2 lanes at a time, not one element at a time; an Elemwise whose only use is a Sum
  over any of its axes is summed in the loop and never stored (before: last axis only); sums
  of stored arrays read SIMD chunks. `tanh` is vectorized (`stanh`, fdlibm's algorithm on
  the existing `expm1`; within 1e-15 relative of libm on the test points). One evaluation of
  the 50-region media mix model: 1.9 ms to 0.7 ms on an M1 Pro. The two million-row
  regression kernels are unchanged, byte for byte. The GPU generators, which rewrite these
  loops by pattern, keep the previous loop shape (`Codegen.narrow_steps = False`).

- Faster compiles for large Scan bodies (#26). PyTensor rewrites every Scan inner graph with
  the compiling mode's rewrites; for `MOJO_ND` (and `compile_model_capi`) that pass now skips
  `local_greedy_distributor`, which took 33 s of the 38 s needed to compile the
  one_comp_mm_elim_abs ODE port (an RK4 gradient body). Medians of 5 runs
  (`bench/scan_compile_time.py`, results in `bench/scan_compile_time.json`): one_comp
  37.9 s -> 6.2 s (PyTensor rewrites 33.4 s -> 2.6 s), lotka_volterra 7.9 s -> 8.3 s (unchanged
  within noise: the rewrite was not its bottleneck). `mojo build` itself is 3-3.5 s for both.
  logp and gradient values are bit-identical on the ports checked and the per-evaluation time
  is unchanged (one_comp 24 vs 23 us, lotka 38 vs 40 us). Outer graphs keep every rewrite.
  The two ODE ports now run in the default posteriordb test set instead of only with
  `PYTENSOR_MOJO_POSTERIORDB_FULL=1`.
- `PYTENSOR_MOJO_STDEXP` (added earlier in this cycle) is removed. Mojo's `std.math.exp` is
  inaccurate (8e-12), and the new vectorized `exp` is accurate and nearly as fast.
- Integer data used in arithmetic and bool masks are packed as float64; index arrays stay
  int64.
- PyTensor semantics are reproduced for numeric Switch conditions, bool upcasts and bool
  Mul / Add.
- The GPU page states the scope of the many-chain path (`gpu_chains.sample_chains`): what it
  is for, what it is tested against and what is out of scope. The hand-written eight-schools
  GPU prototypes moved to `gpu/archive/`, since `pytensor_mojo.gpu_chains` generates such
  kernels from the model; their 10 tests are removed, and the Poisson large-data GPU checks
  are unchanged (#34).

## 0.1.0 (2026-11-26)

First public release: phases 1-3 of the research log.

### Added

- **Phase 1:** feasibility spike, covering Python-to-Mojo call overhead, a hand-written eight
  schools kernel matching PyMC at 1e-10, a backend-interface study, an op census, and a first
  prototype linker.
- **Phase 2:** C-ABI kernel libraries driven by nuts-rs 0.18.3 (`sampler/`, crate
  `mojo-nuts`), matching nutpie's posterior; a hand-written hierarchical regression.
- **Phase 3:** `ndcodegen`, an N-d, fused, SIMD code generator with a run-length scatter and a
  stack workspace arena. Generated kernels come within 1.10x of hand-written ones and sample
  5.3-5.5x faster than nutpie on the regression model.
- Apple GPU (Metal, float32) experiments.
