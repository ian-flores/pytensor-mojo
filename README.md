# pytensor-mojo

[![tests](https://github.com/ian-flores/pytensor-mojo/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ian-flores/pytensor-mojo/actions/workflows/tests.yml)
[![docs](https://img.shields.io/badge/docs-ian--flores.github.io%2Fpytensor--mojo-3f5d72)](https://ian-flores.github.io/pytensor-mojo/)
[![license](https://img.shields.io/badge/license-Apache--2.0-7c8a4e)](https://github.com/ian-flores/pytensor-mojo/blob/main/LICENSE)

**Sample unmodified PyMC models with NUTS, using logp and gradient code compiled to Mojo.**
On data-heavy models it is 2.1x to 5.5x faster than nutpie, with the same sampler and the
same settings, and it matches PyMC's own logp and gradient to rtol 1e-10.

```python
from pytensor_mojo.sample import sample

idata = sample(model)   # any supported PyMC model -> ArviZ DataTree
```

> **Status: experimental research prototype.** The API may change. Tested on
> macOS with Apple Silicon and on Linux (x86-64 and ARM64). Read
> [What's supported](https://ian-flores.github.io/pytensor-mojo/reference/supported/) before
> relying on it.

**Documentation: <https://ian-flores.github.io/pytensor-mojo/>**

## Results

Apple M1 Pro. Both sides run nuts-rs 0.18.3 with identical settings: 4 chains, 1000 tune +
1000 draws, sampling time only, median of 5 runs. nutpie uses its numba backend.

| Model | dim | Mojo + nuts-rs (s) | nutpie (s) | Speedup (median of runs) | Min ESS bulk, Mojo / nutpie |
|---|---:|---:|---:|---:|---:|
| Hierarchical linear regression, N=10k, G=20, K=5 | 28 | 0.294 | 1.611 | 5.46x | 7557 / 7880 |
| Poisson GLM, log link, N=10k, K=5 | 6 | 0.330 | 1.058 | 3.23x | 5005 / 4993 |
| Robust StudentT regression, N=5000, nu free | 6 | 0.260 | 0.636 | 2.44x | 2773 / 2650 |
| Hierarchical Beta-Binomial, G=200 | 202 | 0.1000 | 0.213 | 2.12x | 2152 / 2191 |
| Eight schools, non-centered | 10 | 0.0176 | 0.0148 | 0.86x | 2026 / 2192 |

Effective sample size per draw is the same on both sides, so ESS per second improves by the
same factor. Full methodology and Min / Typ / Max tables are on the
[Benchmarks](https://ian-flores.github.io/pytensor-mojo/benchmarks/) page.

### When it helps

- **It helps most when the gradient cost scales with the data,** for example a regression or
  GLM over thousands of rows. The whole pass over the data becomes one fused SIMD loop.
- **It helps less when each row's work is dominated by a transcendental** (`exp`, `log1p`,
  `lgamma`). Those are vectorized and accurate to under 1 ulp (`lgamma`: under 4 ulp), but they
  still cost several times more than the arithmetic around them. `digamma`, `erf` and `erfc`
  are vectorized too; others, such as `pow`, `sin`, `cos` and the incomplete gamma and beta
  functions, still run as one call per SIMD lane.
- **It doesn't help small models** like eight schools, and at 4 chains it is slightly slower
  (0.86x). Their logp + gradient takes about 50 ns, while the sampler spends about 700 ns per
  leapfrog step on its own work, and that part is identical on both sides.
- **It doesn't run models it can't compile yet**, such as those that need eigen, SVD or QR
  decompositions, or indexing with a boolean mask computed from model variables
  (`x[x > 0]`). Scan (time series and ODEs), general solves, inverses and determinants do
  compile, as do MvNormal, LKJ and exact GPs, with unblocked linear algebra meant for
  matrices up to about 100 x 100. `missing_ops()` lists what a given model is missing. See
  [Supported distributions and ops](https://ian-flores.github.io/pytensor-mojo/reference/supported/).

## How it works

```
PyMC model
  -> PyTensor graph of logp + symbolic gradient    (PyTensor does the autodiff)
  -> ndcodegen: one fused, SIMD Mojo source file   (this project)
  -> shared library with a small C ABI             (mojo build)
  -> mojo-nuts: nuts-rs NUTS in Rust               (no Python per gradient)
  -> ArviZ DataTree
```

- **No autodiff in the backend.** PyTensor already expresses the gradient as ordinary forward
  ops. The backend only has to generate fast code for them.
- **Fusion.** Each pass over the data absorbs everything around it into one loop: gathers like
  `a[g[i]]`, row mat-vecs, sums, the transposed mat-vec, and the scatter-add from the
  gradient of a gather. No data-length temporary arrays are created.
- **Explicit SIMD.** The fused loops are emitted 8 lanes wide, with a scalar tail.
  Run-length accumulation keeps grouped scatter-adds in registers.
- **A C ABI, not Python calls.** Each model exports `<m>_dim` and `<m>_logp_grad`, plus a
  generic `<m>_run`. The Rust driver calls them directly, with the same nuts-rs version and
  defaults as nutpie, so comparisons measure only the logp + gradient code.

Details are on the [Concepts](https://ian-flores.github.io/pytensor-mojo/concepts/) page.

## Quickstart

```bash
pip install pytensor-mojo
```

That installs the package, the ready-built `mojo-nuts` sampler, the Mojo compiler and PyMC.
It needs Python 3.12 to 3.14 on macOS with Apple Silicon or on Linux (x86-64 or ARM64, glibc 2.34+),
and a C compiler for Mojo to link with (`xcode-select --install` on macOS, `gcc` on Linux).
No pixi, conda or Rust.
On an Intel Mac, Windows or older Linux, run it in Docker: see
[Supported platforms and Docker](https://ian-flores.github.io/pytensor-mojo/platforms/).

To work on pytensor-mojo itself, use a checkout with [pixi](https://pixi.sh) and Rust:

```bash
git clone https://github.com/ian-flores/pytensor-mojo.git
cd pytensor-mojo
pixi install                # Mojo 1.2, PyMC, PyTensor, nutpie, ...
pixi run build-sampler      # builds the Rust mojo-nuts driver
pixi run test -n auto       # optional: full test suite, in parallel
```

Save this as `example.py`.

```python
import numpy as np
import pymc as pm
from pytensor_mojo.sample import sample

y = np.random.default_rng(0).normal(3.0, 2.0, size=200)

with pm.Model() as model:
    mu = pm.Normal("mu", np.float64(0), np.float64(10))
    sigma = pm.HalfNormal("sigma", np.float64(5))
    pm.Normal("y", mu, sigma, observed=y)

idata = sample(model, chains=4, tune=1000, draws=1000, seed=1)
print(idata["posterior"]["mu"].mean().item())
```

```bash
python example.py                        # installed with pip
PYTHONPATH=. pixi run python example.py  # repository checkout, not installed
```

The first call compiles the model in about a second, and later calls are served from a
cache. Pass parameters as `np.float64(...)` rather than Python floats, because PyMC 6.4 with
PyTensor 3.3 can store literals as float32 constants (see [Upstream issues](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/upstream-issues.md)).

## Correctness

- **Models nobody wrote for this backend:** all 28
  [posteriordb](https://github.com/stan-dev/posteriordb) reference posteriors ported to PyMC
  compile and match PyMC's logp and gradient (27 at rtol 1e-10, one ill-conditioned GP at a
  documented 1e-6), and 25 match the published reference draws. Of the other 3, two are hard
  to sample and fail the convergence check, and one ODE model uses a simpler integrator than
  Stan's. See the [posteriordb sweep](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/benchmarks/posteriordb.md); speed on those
  mostly small models is roughly at parity with nutpie.
- **Generated logp and gradient** match PyMC's `compile_logp` / `compile_dlogp` at rtol 1e-10
  for every supported model in the test suite, except two GPs whose jittered covariances are
  ill-conditioned (1e-8 and 1e-6, justified per model).
- **Sampled posteriors** match nutpie within Monte Carlo error. The tests check means against
  combined MCSE, standard deviations, R-hat and ESS.
- **Special functions** (`gammaln`, `digamma`, `erf`, `erfc`, ...) are accuracy-tested against
  high-precision references, with per-function ulp bounds. See
  [Special-function accuracy](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/accuracy.md).
- **CI** runs the full suite on macOS arm64, Linux x86-64 and Linux arm64 for every pull
  request, and a wheels workflow installs each platform's wheel into a clean environment on
  Python 3.12, 3.13 and 3.14 and samples a model with it.

## Other tasks

| Command | What it does |
|---|---|
| `pixi run test-rust` | cargo fmt, clippy and the Rust tests |
| `pixi run bench-phase3`, `pixi run bench-phase4` | sampling benchmarks against nutpie |
| `pixi run accuracy` | special-function accuracy tables |
| `pixi run -e docs docs-serve 8000` | the documentation site, locally |

## Learn more

- [Get started](https://ian-flores.github.io/pytensor-mojo/getting-started/): install it and
  sample a first model
- [Sampling a model](https://ian-flores.github.io/pytensor-mojo/guide/sampling/): switching
  from `pm.sample`, the options, predictions, model comparison, saving results
- [Will my model run?](https://ian-flores.github.io/pytensor-mojo/reference/supported/) and
  [troubleshooting](https://ian-flores.github.io/pytensor-mojo/guide/troubleshooting/)
- [Finite discrete variables](docs/guide/discrete.md) with marginalization or
  `sample(model, discrete="gibbs")` on the CPU
- [Fitting several datasets together](docs/gpu.md#fitting-many-datasets-together)
  with the experimental many-chain GPU sampler
- [Sampling on a GPU](https://ian-flores.github.io/pytensor-mojo/gpu/): experimental, and
  which GPUs work
- [Benchmarks](https://ian-flores.github.io/pytensor-mojo/benchmarks/)
- For developers: [compiling models](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/guide/compiling.md),
  [the C ABI](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/guide/c-abi.md), [the `mojo-nuts` CLI](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/guide/sampler-cli.md),
  [environment flags](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/guide/flags.md)
- [Limitations and roadmap](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/limitations.md)
- [Upstream issues found](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/upstream-issues.md): Mojo
  `exp` accuracy and float64 math on NVIDIA GPUs, a nuts-rs storage panic, PyMC float32
  literals, SciPy `gammaln` near its zeros
- [Research log](https://github.com/ian-flores/pytensor-mojo/blob/main/docs/FINDINGS.md): every measurement, phase by phase
- [Contributing](https://github.com/ian-flores/pytensor-mojo/blob/main/CONTRIBUTING.md) and [Changelog](https://github.com/ian-flores/pytensor-mojo/blob/main/CHANGELOG.md)

## Acknowledgements

- [PyMC](https://github.com/pymc-devs/pymc) and [PyTensor](https://github.com/pymc-devs/pytensor),
  for the modelling language, the graph rewrites and the symbolic gradients.
- [nuts-rs](https://github.com/pymc-devs/nuts-rs) and [nutpie](https://github.com/pymc-devs/nutpie),
  for the NUTS implementation and the baseline this project is measured against.
- [Modular](https://www.modular.com/), for [Mojo](https://mojolang.org/).

## License

Apache-2.0. See [LICENSE](https://github.com/ian-flores/pytensor-mojo/blob/main/LICENSE).
