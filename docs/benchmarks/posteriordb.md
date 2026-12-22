# posteriordb

!!! summary "In short"
    28 Stan models from posteriordb, ported to PyMC by hand. All 28 compile and match PyMC's
    log-probability and gradient at relative tolerance 1e-10, except `gp_pois_regr`
    at 1e-6. Sampled with pytensor-mojo, 25 reproduce
    Stan's published reference posterior; the other 3 are explained under
    [Results](../results.md#does-it-give-the-same-answers-as-pymc). These models are mostly
    small, so pytensor-mojo is about as fast as nutpie on them; the speed numbers below are
    from 26 Nov 2026 and predate later speed-ups. Terms: [glossary](../glossary.md).


A coverage sweep over [posteriordb](https://github.com/stan-dev/posteriordb). It uses 28
posteriors that have reference posterior draws, covering GLMs, linear regressions,
hierarchical models, a mixture, time series, a hidden Markov model, Gaussian processes and
ODEs. Each Stan program was ported to PyMC by hand in `bench/posteriordb/models.py`, keeping
Stan's parameterization. The deviations are listed per model in that file and in
`bench/posteriordb_results.json`.

## Method

<div class="ds-conditions" markdown>
For each posterior, `bench/posteriordb/sweep.py`:

1. builds the PyMC model and runs `ndcodegen.missing_ops` on the optimized logp + gradient
   graph;
2. if nothing is missing, compiles the model with `ndcodegen` and checks logp and gradient
   against PyMC's `compile_logp` / `compile_dlogp` on 20 points at **rtol 1e-10**
   (**1e-6** for `gp_pois_regr`) around the
   initial point;
3. samples with `pytensor_mojo.sample` and with nutpie (numba backend): 4 chains,
   1000 tune + 1000 draws, same seed;
4. compares every parameter mean with the posteriordb reference draws (10 chains x 1000
   draws from Stan). A model matches when every \|mean - ref mean\| is under 4.5 combined MCSEs
   (`sqrt(mcse^2 + mcse_ref^2)`), for all of the reference's parameters, and the max R-hat is
   below 1.05.

Timing is sampling only, the median of 3 runs per sampler. For Mojo it is the `mojo-nuts`
sampling time; for nutpie it is `nutpie.sample(..., return_raw_trace=True)`. The kernel column
is the logp + gradient time per evaluation: the Mojo library is timed from Rust, and the
PyTensor numba function from Python, as in [Sampling performance](../benchmarks-full.md).
Hardware and software are the same as on that page.
</div>

Commands:

```bash
pixi run python bench/posteriordb/sweep.py --fetch       # sparse shallow clone into .cache/posteriordb
pixi run python bench/posteriordb/sweep.py               # full sweep, about 25 minutes
pixi run python bench/posteriordb/sweep.py --no-sample   # coverage and PyMC checks only
```

For a long run, use a dedicated output file and repeat the same command if interrupted.

```bash
pixi run --locked python bench/posteriordb/sweep.py --resume --out .cache/results/posteriordb.json
```

Each new result replaces the checkpoint atomically. `--resume` reuses completed measurements,
including reference mismatches, and retries failed or incomplete fits. It checks the CPU,
platform, dataset revision and sweep settings before writing. A fresh invocation without
`--resume` runs every selected model. Use `--merge` separately to replace specific rows in an
existing file and retain its metadata.

## Hierarchical radon models

The [pinned posteriordb revision](https://github.com/stan-dev/posteriordb/tree/91027f9cdd13b7e76283fec3f2898f59d4b83ec4/posterior_database/models/stan)
provides the Minnesota radon observations and Stan programs for five hierarchical regressions,
each in centered and noncentered form. It has no published reference draws for these ten
models. The checks below use fresh local CmdStan draws and stay separate from the 28 cases
in the coverage table.

The models fit 919 observations in 85 counties. Each port keeps the Stan parameterization,
converts county indices to zero-based indices and uses half-normal priors for positive scales.
On an M1 Pro, all ten matched PyMC's log density and gradient at 20 points per model.
At ten additional points per model, PyMC and CmdStan log densities including Jacobians
agreed up to an additive constant. The largest relative discrepancy was below `1e-13` in
each check.

The sampler comparison uses four chains of 1,000 warmup and 1,000 retained draws, seed 1,
and target acceptance 0.9. It checks all **1,572 scalar means**, including the transformed
county effects in the noncentered fits. A run passes when every difference is below 4.5
combined MCSEs, both samplers have maximum R-hat below 1.05 and neither has divergences.

| Model | Free parameters | Centered max z | Noncentered max z | Sampling checks |
|---|---:|---:|---:|---|
| Partially pooled | 88 | 2.49 | 2.98 | Both passed |
| Varying intercept | 89 | 2.42 | 2.65 | Both passed |
| Hierarchical intercept with uranium | 90 | 3.04 | 3.56 | Centered Mojo R-hat reached 1.058 |
| Varying slope | 89 | 2.31 | 2.37 | Both passed |
| Varying intercept and slope | 175 | 2.84 | 3.06 | Centered CmdStan had 46 divergences and R-hat 1.299 |

All ten met the mean criterion. The two centered fits with poor mixing have unreliable
uncertainty estimates. All five noncentered fits passed every check. Full diagnostics are
in `bench/posteriordb/hierarchical_m1.json`. The command writes its JSON before returning
exit status 1 if any model fails the sampling checks.

```bash
pixi run --locked python bench/posteriordb/sweep.py --fetch
pixi run --locked -e baselines python bench/posteriordb/hierarchical.py --out radon.json
```

For the three centered fits whose maximum R-hat exceeded 1.01 in either sampler, a second
run increased warmup to 2,000 draws, retained 4,000 draws and used target acceptance 0.99.
The model with uranium passed, with maximum R-hat of 1.005 in Mojo and 1.006 in CmdStan.
The varying-slope model had eight divergences in CmdStan and none in Mojo. With both
varying intercepts and slopes there were 45 Mojo divergences and 145 CmdStan divergences.
Use the noncentered versions of these two models. The follow-up
diagnostics are in `bench/posteriordb/hierarchical_m1_long.json`.

```bash
pixi run --locked -e baselines python bench/posteriordb/hierarchical.py \
  --out radon-long.json --draws 4000 --tune 2000 --target-accept 0.99 --models \
  radon_mn-radon_variable_intercept_slope_centered \
  radon_mn-radon_hierarchical_intercept_centered \
  radon_mn-radon_variable_slope_centered
```

## Coverage

Status levels:

- `unsupported`: `missing_ops` lists ops the codegen cannot emit.
- `compiles`: the model compiles.
- `matches-PyMC`: logp and gradient also match PyMC at the model's documented tolerance.
- `matches-reference`: the Mojo posterior also matches the reference draws.
- `matches-PyMC (means match reference, R-hat >= 1.05)`: the means agree within their (large)
  MCSEs, but the chains did not mix.

--8<-- "posteriordb_coverage.md"

## Missing ops

The ops are ranked first by how many models each one unblocks on its own, then by how many
models need it. The first table is the census before this sweep added any ops; it is computed
with `ndcodegen_ext` switched off.

--8<-- "posteriordb_ranking.md"

The sweep added the cheap ops at the top of the first table. They live in
`pytensor_mojo/ndcodegen_ext.py`:

- `IncSubtensor` / `SetSubtensor` with constant indices and slices. These appear in the
  gradient of every `beta[i]` term.
- `AllocEmpty`, `CumOp`, `Second` and a stepped `Subtensor`, which PyMC's ordered transform
  needs.
- `SpecifyShape`, `max` / `min` reductions, and `All` over N-d bool arrays.

Phase 11 added `Scan` and its gradients for time series, hidden Markov and ODE models.
See [Limitations and roadmap](../limitations.md).

The linear algebra ops (`Cholesky`, `SolveTriangular`, `AllocDiag`, `ExtractDiag`) were added
in Phase 9 and unblock both exact GPs. `gp_regr` matches PyMC at rtol 1e-10. `gp_pois_regr`
is checked at rtol 1e-6: its covariance has jitter 1e-10, so the Cholesky factor is
ill-conditioned (cond(K) beyond 1e11 at large length scales), and PyMC's own logp and
gradient move by up to 3e-8 and 5e-5 when the inputs are nudged by 1 ulp. Mojo agrees with
PyMC to 1.6e-8 and 1.8e-5.

`missing_ops` had blind spots. On three models it reported nothing missing at baseline, but
codegen still failed or gave wrong answers:

- `dogs` and `dogs_hierarchical`: `All` over a 2-D bool array failed in codegen.
- `nes_logit_model`: a length-1 view `q[1:]` was read with stride 1 inside a fused loop. The
  logp was wrong by up to 66% with no error raised. This is fixed, and a regression test is in
  `tests/test_ndcodegen_ext.py`.

## Result

**Now: all 28 posteriors compile and match PyMC, and 25 match the reference posterior** (the
table above). The three that do not are `eight_schools_centered` and `low_dim_gauss_mix`,
described below, and `one_comp_mm_elim_abs`, an ODE model integrated with a simpler scheme
than Stan's, which nutpie misses by as much.

The rest of this section and the speed section describe the first sweep (26 Nov 2026), when
`Scan` was not yet supported: 23 of the 28 compiled, 23 matched PyMC (22 at rtol 1e-10,
`gp_pois_regr` at its documented 1e-6), and 21 matched the reference posterior. The two that
did not match are sampling problems, not codegen problems:

- `eight_schools_centered` is the funnel. Mojo had R-hat 1.06 and 26 divergences; nutpie
  had R-hat 1.03 and 36 divergences with the same seed (1.13 in an earlier run of the sweep).
- `low_dim_gauss_mix`: with seed 1, one of the four Mojo chains stayed in the degenerate mode
  where the two components merge (135 divergences, R-hat 1.58). Seeds 2 and 3 mix on all
  four chains. The logp and gradient along the stuck chain match PyMC.

nutpie matches the reference on 22 of the 23. It fails on `accel_gp`, with 3087 divergences
and R-hat 4.1; Mojo has 235 divergences and matches. All five unsupported models are blocked
by `Scan`.

## Speed

The median speedup is 0.91x (range 0.21x to 2.51x, 23 models; the two GPs were timed with one
run per sampler, the others with three). Most of these posteriors are
small (N <= 1200, dim <= 10). There the Mojo kernel is as fast as numba or faster
(0.03-2 us per evaluation), but the whole run takes only 0.02-0.3 s, and the differences come
from sampler-side costs and step counts, not from the kernel. Step counts were not recorded
by this sweep. Larger logistic models gain 1.1-1.5x (`wells_dist`, `nes_logit_model`, `dogs`).
Two larger models are slower than nutpie:

- `diamonds` (N=5000, K=24), 0.21x, with a kernel of 169 us against numba's 47 us: the
  gradient term `Xc^T ((y - mu) / sigma^2)` is not fused.
  PyTensor places the division after the `ExpandDims`, so the coldot pattern does not match.
  The kernel then falls back to a 2-D elemwise plus a scalar `Dot` loop (no BLAS).
- `accel_gp`, 0.44x (11 us against 5.9 us): the same unfused scalar `Dot` loops, on the
  133 x 40 and 133 x 20 basis-function matrices.

The exact GPs (N = 11) have kernels of 6.9 us (`gp_regr`, numba 8.9 us) and 1.9 us
(`gp_pois_regr`, numba 8.4 us). `gp_pois_regr` samples 2.5x faster than nutpie; `gp_regr`
takes 0.065 s against 0.047 s (0.73x). Both are single timing runs, so read them as a
survey.

The data-bound regressions in [Sampling performance](../benchmarks-full.md) are fused and gain
2-5x. Extending the fusion planner to these graph shapes is the next speed item.
