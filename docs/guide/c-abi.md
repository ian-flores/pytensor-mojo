# The C ABI

For people who want to call a compiled model from C, C++, Rust or any other language that can
load a shared library. A Python user does not need this page: `sample()` uses it internally.
The [mojo-nuts sampler](sampler-cli.md) is a complete example of a caller.

Every library built by `compile_model_capi(model, "m")` exports three C functions. The
hand-written baselines in `mojo_capi/` export the first two.

```c
int32_t m_dim(const double* data);
int32_t m_logp_grad(const double* data, const double* x, double* grad, double* logp);
int32_t m_run(int64_t* tab, int64_t* shp);
```

| Function | Contract |
|---|---|
| `m_dim` | Returns the length of `x` and `grad` |
| `m_logp_grad` | Reads `x[0..dim)`, writes `grad[0..dim)` and `*logp`. Returns 0 on success, or 1 if a parameter check failed or logp is not finite. A non-zero status is reported to nuts-rs as a recoverable error, so the point is rejected. |
| `m_run` | Generic entry point. `tab` holds buffer addresses (inputs, array constants, outputs) and `shp` the input dims. Used by the [MOJO_ND mode](compiling.md#running-your-own-pytensor-graphs-mojo_nd). |

Properties of `m_logp_grad`:

- **Reentrant.** The per-call workspace is a stack array, or one heap arena when it is large.
  There is no global state; `lgamma_r` is used instead of `lgamma`. Several sampler threads can
  share one `data` buffer.
- **No allocation** when the workspace is small and static.
- **Libraries are self-contained** apart from the Mojo runtime libraries. Their rpath points to
  the pixi environment, so no `DYLD_*` variables are needed.

Calling it from Python with `ctypes`:

```python
from pytensor_mojo.ndlinker import CapiModel
cm = CapiModel(so_path, "m", data)
status, logp, grad = cm(x)
```

## Mixed CPU models

`pytensor_mojo.discrete.compile_mixed` adds a prefix of int64 slots to the ordinary data
buffer. These hold a count `n`, then `n` initial values, `n` lower bounds and `n` support
sizes. Use the returned layout's `set_start` to initialize the prefix. Each chain owns its
own copy. The driver calls `int32_t m_gibbs_check(const double *data, size_t length)`
with the length in double slots to verify the buffer layout and the support sizes before
allocating the score buffer. The ordinary logp and gradient entry point reads the discrete values there and
takes only the continuous coordinates in `x`. The extra entry point is

```c
int32_t m_gibbs(double *data, const double *x, size_t slot, double *scores);
```

For the zero-based discrete coordinate `slot`, provide room for its support size in
`scores`. The function temporarily modifies that coordinate, restoring it before returning.
It writes unnormalized conditional log probabilities, starting at the lower bound. The
driver samples one of those values and stores it back into the prefix. See
[Finite discrete latent variables](discrete.md).

## Libraries that evaluate on a GPU

A model library may keep its data on a GPU. It then also exports:

| Symbol | Purpose |
|---|---|
| `<name>_gpu_init(data) -> handle` | Called once after loading. Creates the GPU context, copies the data to the device and returns a non-zero handle (0 on failure). |
| `<name>_gpu_free(handle)` | Optional. Called when the sampler drops the library. |

When `_gpu_init` is present, `mojo-nuts` passes the handle to `<name>_logp_grad` in place of
the `data` pointer and holds a lock around each call, because one GPU context serves all
chains. Chains therefore take turns on the GPU.

Two kinds of library do this (experimental; see issue #56):

- `pytensor_mojo.gpucodegen.compile_model_gpu(model, name, dtype)` generates one from a PyMC
  model, and `sample(model, device="gpu")` uses it. Its `data` buffer is the usual packed
  constants followed by extra int64 tables (the row order and chunk boundaries of loops with
  group lookups), so pass the buffer that `compile_model_gpu` returns, not the one from
  `compile_model_capi`.
- `gpu/poisson_glm_gpu.mojo` is a hand-written one, kept as the speed reference for the
  generated kernels.

The many-chain libraries of `pytensor_mojo.gpu_chains` do not follow this ABI: the sampler's
transitions run inside the library, so `mojo-nuts` has nothing to drive. They export
`<name>_mc_init`, `_mc_set_state`, `_mc_step`, `_mc_get` and `_mc_free`, which
`gpu_chains.ChainModel` wraps. See [Sampling on a GPU](../gpu.md).
