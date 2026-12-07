# Compiling models

`sample()` compiles your model and samples it in one call. This page is for when you want the
compiled model on its own: to call it from another program, to sample it with `mojo-nuts`
directly, or to look at the generated Mojo code.

## What `sample()` does, step by step

```python
from pytensor_mojo.ndlinker import compile_model_capi

so_path, data, dim, info = compile_model_capi(model, "poisson")   # build lib<name>_<hash>.dylib (.so on Linux)
data.astype("<f8").tofile("poisson.f64")                           # the model's data, for the sampler
```

```bash
sampler/target/release/mojo-nuts --lib <so_path> --model poisson --data poisson.f64 \
    --chains 4 --tune 1000 --draws 1000 --seed 1 --out trace.json
```

```python
import json
from pytensor_mojo.sample import raw_to_datatree

idata = raw_to_datatree(model, json.load(open("trace.json")))   # back to PyMC's variables
```

`trace.json` holds the draws in the unconstrained space (where every parameter can take any
real value), per-draw divergence flags and step counts, and the sampling time. Its format is
described in [The mojo-nuts sampler](sampler-cli.md). `raw_to_datatree` maps the draws back to
the model's own variables. (`sample()` also passes PyMC's initial point with `--init`.)

## From a PyMC model to a shared library

```python
from pytensor_mojo.ndlinker import compile_model_capi
so_path, data, dim, info = compile_model_capi(model, "mymodel")
```

| Return value | Meaning |
|---|---|
| `so_path` | Path of `libmymodel_<hash>.dylib` (macOS) or `libmymodel_<hash>.so` (Linux) in the cache directory |
| `data` | float64 array to pass as the `data` argument of the C ABI (constants, see below) |
| `dim` | Length of the flat unconstrained parameter vector |
| `info` | Dict with the generated Mojo `source`, its path, the constant list and output shape expressions |

The steps are:

1. **Flat logp + gradient graph.** The model's value variables (the unconstrained parameters,
   in `model.value_vars` order) are replaced by slices of one flat vector `q` of static length
   `dim`. The graph computes `model.logp(jacobian=True)` and `pytensor.grad` of it, concatenated
   in the same order. This is the graph behind PyMC's `compile_logp` / `compile_dlogp`.
2. **PyTensor rewrites.** The graph is optimized with the `fast_run` rewrites, including the
   FusionOptimizer that builds elementwise Composites. The C-only, BLAS, inplace and
   numba-specific passes are excluded.
3. **Code generation.** `ndcodegen` emits one Mojo source file for the optimized graph (see
   [Concepts](../concepts.md)).
4. **Build.** `mojo build --emit shared-lib` produces the library. Builds are cached by a hash
   of the source: about 1.2 s cold, near zero on a cache hit.

## Constants and the `data` buffer

Array constants such as observed data, design matrices and group indices are not written into
the source. They are packed into `data`:

- **Header:** `data[0]` holds the number of constants and `data[1..n]` their offsets, stored
  bitwise as int64.
- **Payloads** follow, one per constant.
- **Integer arrays used only as gather/scatter indices** stay int64, stored bitwise.
- **All other integer arrays** (counts, Bernoulli outcomes) and **bool masks** are converted to
  float64, which is exact for these values.
- **2-D constants** used as the left operand of a fused mat-vec are stored column-major, so
  that SIMD loads along the data axis are contiguous.

## Requirements on the model

- **Static shapes.** Every free variable needs a static shape. Data constants have static
  shapes automatically.
- **Supported ops only.** Every op in the optimized graph must be supported; check with
  `missing_ops` ([Troubleshooting](troubleshooting.md)).
- **float64.** Computation is float64 (`pytensor.config.floatX = "float64"`, the PyMC default
  on CPU).

## Running your own PyTensor graphs (`MOJO_ND`)

For PyTensor users who want to run their own computation graphs, not PyMC models, through
the Mojo code generator. If you only sample PyMC models, skip this section.

The code generator also works as an ordinary PyTensor backend:

```python
import pytensor, pytensor.tensor as pt
from pytensor_mojo.ndlinker import MOJO_ND

x = pt.dmatrix("x"); v = pt.dvector("v")
f = pytensor.function([x, v], [pt.exp(x) * v[None, :], (x ** 2).sum(axis=1)], mode=MOJO_ND)
```

`MOJO_ND` is a `Mode` with the `MojoNDLinker` (a PyTensor `JITLinker`) and the same rewrites
used for models. On first use it compiles one library per function and calls it through
`ctypes`. Runtime shapes are supported: one compiled function accepts inputs of any size that
matches the graph's static dimensions.

### When to use it

| Use | Fit |
|---|---|
| Testing generated code against PyTensor's C backend on small graphs | Good. This is how the unit tests use it. |
| Inner loops called from Python | Poor. Each call pays PyTensor's Function overhead of about 2 us plus `ctypes` marshalling. |
| Sampling | Use the C ABI with `mojo-nuts` instead |

A failing `CheckParameterValue` raises `ValueError("... status 1 ...")`.
