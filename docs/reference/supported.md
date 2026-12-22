# Will my model run?

## The short answer

The quickest answer is to try it: `sample(model)` raises `NotImplementedError` naming the
first thing it cannot compile. As a guide:

**Known to work** (each compiles, matches PyMC, and samples to PyMC's posterior in at least one
gallery notebook or test model):

- GLMs: normal, logistic, Poisson, negative binomial, robust (Student-t) regressions;
- hierarchical (multilevel) models, centered or not;
- censored and truncated regressions;
- mixtures, including Gaussian, Dirichlet-process and Dirichlet-multinomial;
- [finite discrete unknowns](../guide/discrete.md) in mixed models, by marginalization or
  experimental CPU NUTS with `discrete="gibbs"`;
- multivariate normals, LKJ correlation priors, exact and HSGP Gaussian processes;
- [real symmetric eigendecompositions, SVD and blocked Cholesky](../guide/linear-algebra.md);
- time series and ODEs written with `pytensor.scan`, over a fixed number of steps, a number
  read at run time from shapes or integer inputs, or until a condition holds (`until`);
- order statistics and ranks with `pt.sort` / `pt.argsort`, including their gradient;
- hand-written missing-data models that index with a mask built from data
  (`x[~np.isnan(data)]`, `pt.set_subtensor(x[mask], values)`).

**Does not work yet:**

- **indexing with a boolean mask computed from model variables** (`x[x > 0]`); a mask built
  from data, such as `x[~np.isnan(data)]` in hand-written missing-data models, does work, as
  does PyMC's automatic imputation of `NaN`s in `observed=`;
- Bessel functions whose order is computed at run time or is not supported (`Ive` other than
  an integer in -2..2, `Jv` other than an integer in -50..50, `Kve` other than an integer or
  half-integer in -50..50);
- general nonsymmetric eigenproblems and QR decompositions;
- `hyp2f1` where SciPy has no real value either: it returns inf for z > 1 (outside the
  polynomial cases) and at poles of c, as `scipy.special.hyp2f1` does; complex arguments are
  not planned (`owens_t` and `hyp2f1` with their gradients do work);
- PyMC helpers built from `OpFromGraph` whose inside uses any of the above;
- minibatching, variational inference, unbounded discrete unknowns and general-purpose
  Metropolis steps. Use PyMC directly for them.

## Other limits

- **Platform:** Apple Silicon Macs, and Linux on x86-64 or ARM64. On Linux ARM64 servers
  (Arm Neoverse-V2) the compiled model runs at about half the speed it reaches on an M1 or an
  x86-64 server; the cause is not known yet
  ([#65](https://github.com/ian-flores/pytensor-mojo/issues/65)).
- **GPUs:** experimental, in two forms. `sample(model, device="gpu")` moves a model's long
  loops over the data to the GPU, for models with 100,000 rows or more.
  `gpu_chains.sample_chains(model)` runs thousands of HMC chains of a small model on the GPU.
  Models that need Bessel, inverse error, incomplete gamma or beta functions, or large matrix
  routines, raise `NotImplementedError` with the reason. Tested on one NVIDIA L4 and one
  Apple M1 Pro; the V100 does not work ([which GPUs work](../gpu.md#which-gpus-work)).
  [Guide](../gpu.md), [measurements](../benchmarks-full.md#gpus).
- **Shapes:** fused loops specialize on static sizes. `sample()` and `compile_model_capi`
  freeze `pm.Data` and mutable dims at each call, so after `pm.set_data` with a new size the
  model is compiled again, with nothing to change on your side. Reshape targets,
  `set_subtensor` indices and index arrays may also have sizes known only at run time; such
  graphs then use unfused loops for mat-vecs and scatters
  ([#28](https://github.com/ian-flores/pytensor-mojo/issues/28)).
- **Sampler:** NUTS with a diagonal or low-rank mass matrix; no dense mass matrix.
- **Linear algebra:** plain loops without BLAS, meant for matrices up to about 100 x 100.
  Larger Gaussian processes run, but slower than nutpie.
- **Numbers:** all computation is float64. The one exception is a GPU run in float32, the only
  choice on Apple GPUs.
- **Compatibility:** `sample()` takes `pm.sample`'s arguments, with the differences listed in
  [Sampling a model](../guide/sampling.md#switching-from-pmsample).
- **Everything not done yet** is listed, with one issue per item, in
  [issue #36](https://github.com/ian-flores/pytensor-mojo/issues/36).

The rest of this page lists exactly which distributions and operations are covered. It is
generated from the code (`docs/gen/build_assets.py`), and `tests/test_docs_generated.py` fails
if it falls out of date.

## Distributions

Every row below is also verified numerically: logp and gradient match PyMC at rtol 1e-10 on
24 points (`tests/test_phase4_models.py`). Likelihood rows use free parameters under simple
priors; prior rows use constant parameters and the default transform.

--8<-- "distributions.md"

Beyond single distributions, five complete models are sampled and checked against nutpie
([Benchmarks](../benchmarks.md)): a hierarchical linear regression, a Poisson GLM, a robust
StudentT regression, a hierarchical Beta-Binomial, and eight schools.

Multivariate models with linear algebra (`bench/phase9_linalg.py`,
`tests/test_linalg_models.py`) compile and match PyMC:

- `MvNormal` with a fixed covariance, and with `chol` from `LKJCholeskyCov`;
- exact GPs: `pm.gp.Marginal` (marginal likelihood) and `pm.gp.Latent` (non-centred prior),
  with `ExpQuad` covariances.
- `pt.linalg.det` in a `Potential`, a likelihood whose mean is `pt.linalg.solve(M, b)`, a
  hand-written MvNormal logp with `slogdet` and a positive-definite solve, and `MvNormal` with a
  batch of covariances (`Blockwise` Cholesky).

The marginal GP and the LKJ model are also sampled and checked against nutpie.

## Tensor ops

--8<-- "supported_ops.md"
