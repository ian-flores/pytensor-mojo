# Troubleshooting

## My model does not compile

`sample(model)` stops at the first operation it cannot compile. To see **every** missing
operation at once, for example before deciding whether a model is worth porting, run:

```python
import pytensor
from pytensor.compile.mode import Mode
from pytensor_mojo.ndcodegen import missing_ops
from pytensor_mojo.ndlinker import QUERY, _Capture, flat_logp_grad

q, logp, grad, dim = flat_logp_grad(model)          # the function NUTS will evaluate
_Capture.sink.clear()
pytensor.function([q], [logp, grad], mode=Mode(_Capture(), QUERY))   # optimize it, as sample() does
tensor_missing, scalar_missing = missing_ops(_Capture.sink[-1])
print(tensor_missing, scalar_missing)               # both empty: the model compiles
```

The names are PyTensor operation names, which do not always match the PyMC code that created
them. Common ones and where they come from:

| Missing operation | Usually comes from | Status |
|---|---|---|
| `AdvancedSubtensor[data-dependent bool mask]`, `AdvancedIncSubtensor[data-dependent bool mask]` | indexing with a boolean mask computed from model variables, such as `x[x > 0]`, whose size changes from one evaluation to the next | not supported; use `pt.switch(x > 0, ..., 0.0)` or a weighted sum. A mask built from data, such as `x[~np.isnan(data)]`, does work |
| `GammaIncInv`, `GammaIncCInv`, `BetaIncInv` | quantile functions of gamma- and beta-family distributions (`icdf`), not logp | not supported; `GammaInc`, `GammaIncC`, `BetaInc` and their `ScalarLoop` gradients (censored / truncated likelihoods) are |
| `Eig`, `Eigh`, `SVD`, `QR` | `pt.linalg.eigh`, `svd`, `qr` | not supported; Cholesky, solves, `inv`, `det` and `slogdet` are |
| `OpFromGraph` | some PyMC helpers wrap a subgraph in one op | supported when everything inside it is |
| `MinibatchIndexRV` | `pm.Minibatch` | out of scope |

See [Supported distributions and ops](../reference/supported.md) for the full list. If a
missing operation blocks a model you care about, please open an issue with the model.

## Error messages

| Message | Cause | What to do |
|---|---|---|
| `NotImplementedError: MojoND: unsupported op X` | an operation without code generation | see the table above |
| `NotImplementedError: MojoND: unsupported scalar op X` | an elementwise function without an implementation, e.g. `GammaIncInv` | same |
| `NotImplementedError: value vars need static shapes` | a free variable whose shape is not known until run time | give the variable an explicit `shape=` |
| `NotImplementedError: runtime K in fused rowdot` (or `coldot`) | a matrix product whose inner dimension is not known when the model is compiled, typically a `pm.Data` matrix passed to `compile_model_capi` or `MOJO_ND` directly | `sample()` freezes `pm.Data` itself and does not raise this. When compiling yourself, freeze first: `compile_model_capi(pymc.model.transform.optimization.freeze_dims_and_data(model), name)`, or give the matrix a static shape |
| `RuntimeError: mojo build failed for ...` | the generated Mojo code did not compile: a bug in pytensor-mojo | please report it, with the `.mojo` file path from the message |
| `mojo-nuts not found` | the wheel's sampler is missing from the environment's `bin/`, or (source checkout) the sampler is not built | `pip install --force-reinstall pytensor-mojo`; in a checkout `pixi run build-sampler`; or point `PYTENSOR_MOJO_SAMPLER` at the binary |
| `mojo compiler not found` | the Mojo compiler is not in this Python environment | `pip install mojo-compiler`, or set `PYTENSOR_MOJO_COMPILER` |
| `unable to find suitable c compiler for linking` | Mojo links each compiled model with the system C compiler and found none | macOS: `xcode-select --install`. Debian or Ubuntu: `sudo apt-get install gcc libc6-dev` |
| `error: unable to locate module 'std'` in a `mojo build failed` message | the compiler is looking for its standard library in the wrong place, usually because of environment variables left over from another Mojo install | pip install (`mojo-compiler`): unset `MODULAR_MOJO_MAX_IMPORT_PATH` and the other `MODULAR_MOJO_MAX_*` variables, which override the paths the pip package sets. Conda or pixi install: activate the env, or unset `MODULAR_HOME` (pytensor-mojo then sets it), or set `MODULAR_HOME=<env>/share/max` |
| `GPU architecture 'nvidia:sm_70' is not supported` | a Tesla V100: Mojo 1.2 cannot compile for it | use another NVIDIA GPU; see [which GPUs work](https://ian-flores.github.io/pytensor-mojo/gpu/#which-gpus-work) |
| `NotImplementedError: MojoND GPU: no loop can run on the GPU: ...` from `sample(model, device="gpu")` | no loop in the model qualifies for the GPU; the message gives the reason for each loop (too short, needs a function with no device version, ...) | sample on the CPU (`device` left out), or see what a loop must do to move to the GPU on the [GPU page](https://ian-flores.github.io/pytensor-mojo/gpu/#large-data) |
| `NotImplementedError: many-chain GPU: ...` from `gpu_chains.sample_chains` | the model needs a function with no device version, or code the many-chain generator cannot move | use `sample()` on the CPU; the functions available on the GPU are listed on the [GPU page](https://ian-flores.github.io/pytensor-mojo/gpu/#math-functions-on-the-gpu) |
| `x86_64-conda-linux-gnu-ld: ... undefined reference to 'dlopen@GLIBC_2.34'` (or `aarch64-...`, `dladdr`, `log2@GLIBC_2.29`) from `mojo build prog.mojo -o prog` on Linux | Mojo links with the first `gcc` on `PATH`, and in a conda environment that is conda's gcc, whose default sysroot has glibc 2.28, older than Mojo's runtime needs. Shared libraries, which pytensor-mojo builds, are not affected | in a checkout, `pixi install` (the environment pins a glibc 2.34 sysroot since #60). In another conda environment, `conda install "sysroot_linux-64>=2.34"` (`sysroot_linux-aarch64` on ARM64), or put the system compiler first: `PATH=/usr/bin:$PATH mojo build ...`. Setting `CC` has no effect |
| `ValueError: ... status 1` | a parameter check failed (in the `MOJO_ND` mode only) | an input is outside the distribution's support |

## The sampler warns about divergences or high R-hat

Divergences and high R-hat mean the samples may not represent the posterior. pytensor-mojo uses
the same NUTS as nutpie, so if nutpie struggles with a model, pytensor-mojo will too. The usual
remedies apply: a non-centered parameterization for hierarchical models, a higher
`target_accept` (for example `sample(model, target_accept=0.95)`), or more `tune` steps.
For strongly correlated posteriors, try `sample(model, mass_matrix="low_rank")`. If many draws
have `idata["sample_stats"]["reached_max_treedepth"]` set, raise `maxdepth`; if
`azs.bfmi(idata)` is below 0.3, the energy plot (`arviz_plots.plot_energy(idata)`) shows how
badly momentum resampling explores the energy. Plotting needs matplotlib, which
`pip install pytensor-mojo` does not install; without it ArviZ uses a backend that draws
nothing (`show()` raises "'none' backend objects can't be shown"). Run `pip install matplotlib`.

One case where pytensor-mojo and nutpie differ: posteriors with long, flat exponential tails
in the unconstrained space, such as log-scale rates under a vague `Gamma(0.01, 0.01)` prior
with few or no events (the gallery's `survival_analysis`). There nutpie's default
mass-matrix estimate, `sqrt(var(draws) / var(gradients))`, blows up during warmup and the
chains freeze: the step size falls to 1e-10 or less, every draw has
`reached_max_treedepth` set, and R-hat is far above 1. pytensor-mojo guards that estimate
by default: when a warmup window gives a variance more than 1e6 times the variance of the
draws themselves (it can never exceed it for a proper posterior), that chain switches to the
draw variance, as PyMC and Stan use, for the rest of warmup. `survival_analysis` then
converges (R-hat 1.007, PyMC 1.007). The guard leaves every other model alone: a chain where
it does not fire gives exactly the draws nutpie's estimate would. Whether it fired is in
`idata["sample_stats"].attrs["mass_matrix_guard_fallback_chains"]`.

To use the draw variance from the start, or to turn the guard off (nutpie's behaviour):

```python
idata = sample(model, mass_matrix="draw")          # mojo-nuts --mass-matrix draw
idata = sample(model, mass_matrix_guard=False)     # mojo-nuts --mass-matrix-guard off
```

See [#29](https://github.com/ian-flores/pytensor-mojo/issues/29). If PyMC's sampler
converges and ours does not on some other model, please report it.

## logp differs from SciPy (but not from PyMC) by about 1e-9

PyTensor stores Python float literals such as the `5.0` in `pm.Normal("mu", 0, 5.0)` as
float32 constants. pytensor-mojo reproduces PyTensor's graph exactly, so it agrees with PyMC,
but a comparison against SciPy will differ slightly. Write `np.float64(5.0)` when you need
exact constants.
