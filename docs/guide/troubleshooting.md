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
| `NotImplementedError: MojoND: unsupported scalar op X` | an elementwise function without an implementation, e.g. `Hyp2F1` | same |
| `NotImplementedError: value vars need static shapes` | a free variable whose shape is not known until run time | give the variable an explicit `shape=` |
| `NotImplementedError: runtime K in fused rowdot` | a matrix product whose inner dimension is not fixed | pass the data as a constant array, not a shared variable that may change size |
| `RuntimeError: mojo build failed for ...` | the generated Mojo code did not compile: a bug in pytensor-mojo | please report it, with the `.mojo` file path from the message |
| `mojo-nuts not found` | the sampler is not built (source checkout) or the environment's `bin/` is not where the wheel installed it | `pixi run build-sampler`, or point `PYTENSOR_MOJO_SAMPLER` at the binary |
| `mojo compiler not found` | Mojo is not installed: it is not on PyPI | install it from the `https://conda.modular.com/max` conda channel (`pixi add mojo`), or set `PYTENSOR_MOJO_COMPILER` |
| `error: unable to locate module 'std'` in a `mojo build failed` message | `mojo` runs outside its activated conda/pixi env and `MODULAR_HOME` points elsewhere | activate the env, or set `MODULAR_HOME=<env>/share/max` |
| `ValueError: ... status 1` | a parameter check failed (in the `MOJO_ND` mode only) | an input is outside the distribution's support |

## The sampler warns about divergences or high R-hat

Divergences and high R-hat mean the samples may not represent the posterior. pytensor-mojo uses
the same NUTS as nutpie, so if nutpie struggles with a model, pytensor-mojo will too. The usual
remedies apply: a non-centered parameterization for hierarchical models, a higher
`target_accept` (for example `sample(model, target_accept=0.95)`), or more `tune` steps.

One known exception: on some models (the gallery's `survival_analysis`) this sampler fails to
adapt while PyMC's own sampler succeeds. If PyMC's sampler converges and ours does not, use
PyMC's for that model, and please report it.

## logp differs from SciPy (but not from PyMC) by about 1e-9

PyTensor stores Python float literals such as the `5.0` in `pm.Normal("mu", 0, 5.0)` as
float32 constants. pytensor-mojo reproduces PyTensor's graph exactly, so it agrees with PyMC,
but a comparison against SciPy will differ slightly. Write `np.float64(5.0)` when you need
exact constants. See [Upstream issues](../upstream-issues.md).
