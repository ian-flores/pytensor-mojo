# Environment flags

You do not need any of these to use pytensor-mojo. They are for debugging (for example,
checking whether a result changes when the fast special functions are swapped for the system
math library), for benchmarking, and for moving the cache or the sampler binary.

Flags are read when `pytensor_mojo` is imported. The code-generation flags change the generated
source, so they also change the cache key; the location flags (`*_CACHE`, `*_SAMPLER`,
`*_COMPILER`) do not.

| Flag | Default | Effect |
|---|---|---|
| `PYTENSOR_MOJO_LIBM=1` | off | `exp`, `log`, `log1p`, `expm1`, `gammaln`, `erf` and `erfc` call libm one SIMD lane at a time, `psi` uses the previous per-lane implementation and `erfcx` a per-lane libm form, instead of the vectorized implementations in `pytensor_mojo.mojo_math` |
| `PYTENSOR_MOJO_RECIP=1` | off | Inside SIMD loops, `x / s` with a loop-invariant scalar `s` becomes `x * (1 / s)` |
| `PYTENSOR_MOJO_SIMD=N` | 8 | SIMD width of the main loops (float64 lanes) |
| `PYTENSOR_MOJO_UNROLL=N` | 1 | Explicit unroll factor for fused 1-D CPU loops (1, 2 or 4). The default leaves unrolling to the compiler. |
| `PYTENSOR_MOJO_CACHE=DIR` | `pytensor_mojo/__mojocache__` in a source checkout; `~/Library/Caches/pytensor-mojo` (macOS) or `$XDG_CACHE_HOME/pytensor-mojo` when installed | Location of generated sources and libraries |
| `PYTENSOR_MOJO_SAMPLER=PATH` | auto | `mojo-nuts` binary used by `pytensor_mojo.sample`. Auto: `PATH`, then the Python environment's `bin/` (where `pip install` puts it), then `sampler/target/release/` in a checkout |
| `PYTENSOR_MOJO_COMPILER=PATH` | auto | `mojo` compiler. Auto: `PATH`, then the `bin/` of the running Python's environment (or its base env, for a venv made from a pixi/conda Python). If `MODULAR_HOME` is unset and `mojo` sits in a conda prefix, it is set to `<prefix>/share/max` for the build |
| `PYTENSOR_MOJO_NO_EXT=1` | off | Disables the extension ops in `pytensor_mojo/ndcodegen_ext.py` (baseline census) |

`PYTENSOR_MOJO_STDEXP` (rev 0.2-dev, Phase 4) has been retired. It selected Mojo's
`std.math.exp`, which is fast but has up to 8e-12 relative error. The vectorized `exp` that is
now the default is within 1 ulp and nearly as fast.

## Measured trade-offs

### Vectorized transcendentals (default) vs `PYTENSOR_MOJO_LIBM=1`

<div class="ds-spec" markdown>

--8<-- "kernels7_spec.md"

</div>

Accuracy: the vectorized functions are within 0.91 ulp (exp, log, log1p, expm1) and 3.71 ulp
(lgamma, x > 0), measured over 10M points each; see
[Special-function accuracy](../accuracy.md). libm is within about 1 ulp. Models with no
transcendentals in their per-row work (the regression, eight schools) are unaffected or a few
nanoseconds slower per evaluation, which does not show in sampling time.

### Vectorized psi, erf, erfc, erfcx (Phase 10)

<div class="ds-spec" markdown>

--8<-- "kernels10_spec.md"

</div>

"Before" is the previous main branch, except for the censored normal: it needs `erfcx`, which
earlier revisions could not compile, so its baseline is `PYTENSOR_MOJO_LIBM=1` (per-lane libm
erf, erfc and erfcx, plus per-lane exp, log and log1p). On M1 the branch-free erf/erfc, which
evaluates every piece that some lane needs, costs about the same as per-lane libm, so the
probit and Beta-Binomial kernels are unchanged; the gain of this phase is accuracy (erf within
1 ulp, erfc within 2, psi within 2 where it was within 15) and `erfcx`.

### `PYTENSOR_MOJO_RECIP`

| Parameter | Conditions | Default | Flag on | Unit |
|---|---|---:|---:|---|
| HLR logp + gradient time | N=10k, from Rust | 19.9 | 18.6 | us |
| Rounding change | per division | 0 | 1-2 | ulp |

<div class="ds-conditions" markdown>
Test conditions: Apple M1 Pro, Mojo 1.2.0. The kernel timings alternate the two builds in the
same window (7 rounds, minimum). The `PYTENSOR_MOJO_RECIP` error figures are measured only on
the model named, and that flag is not covered by the default test suite.
`PYTENSOR_MOJO_LIBM=1` is covered by `tests/test_mojo_math.py`.
</div>
