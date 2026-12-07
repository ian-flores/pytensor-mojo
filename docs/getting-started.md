# Getting started

This page takes you from nothing installed to a sampled PyMC model, checked against PyMC,
in about five minutes.

## Install

```bash
pip install pytensor-mojo
```

That one command installs everything: the Python package, the `mojo-nuts` sampler (already
built), the Mojo compiler, PyMC and PyTensor. It takes under a minute on a fresh machine.
You do not need pixi, conda, Rust or a clone of the repository.

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install pytensor-mojo
```

or, to run one script without setting anything up:

```bash
uv run --with pytensor-mojo my_script.py
```

### What your machine needs

| What | Detail |
|---|---|
| Operating system | macOS on Apple Silicon (M1 or later), or Linux on x86-64 or ARM64 with glibc 2.34 or later (Ubuntu 22.04, Debian 12, Fedora 35 and newer) |
| Python | 3.12, 3.13 or 3.14 |
| A C compiler | Mojo uses it to link each compiled model. macOS: `xcode-select --install` (Xcode command-line tools 16 or later). Debian or Ubuntu: `sudo apt-get install gcc libc6-dev`. Many machines already have one. |

The C compiler is the only thing `pip` cannot install for you. If it is missing, the first
call to `sample` stops with a message that names the command above.

Compiled models are cached in `~/Library/Caches/pytensor-mojo` on macOS and
`~/.cache/pytensor-mojo` on Linux. To sample on an NVIDIA GPU, install the extra:
`pip install "pytensor-mojo[gpu]"`.

### In a pixi or conda environment

If your project already uses pixi or conda, add the package from PyPI. `pip` brings its own
copy of the Mojo compiler, so you do not need the Modular conda channel:

```bash
pixi add python
pixi add --pypi pytensor-mojo
```

### From a source checkout (for development)

This is the only route that needs [pixi](https://pixi.sh) and Rust (`cargo`):

```bash
git clone https://github.com/ian-flores/pytensor-mojo.git
cd pytensor-mojo
pixi install            # create the environment
pixi run build-sampler  # build the sampler
```

Run your scripts from the repository root with `PYTHONPATH=.`:

```bash
PYTHONPATH=. pixi run python my_script.py
```

Optional: `pixi run test -n auto` runs the full test suite in parallel and confirms everything
works on your machine. It is slow: about 15 to 35 minutes on GitHub's CI runners, depending
on the platform.

## Sample a model

Write an ordinary PyMC model, then call `sample` instead of `pm.sample`:

```python
import numpy as np
import pymc as pm
from pytensor_mojo.sample import sample

# 10,000 counts that depend on 5 predictors
rng = np.random.default_rng(0)
X = rng.normal(scale=0.3, size=(10_000, 5))
y = rng.poisson(np.exp(1.0 + X @ rng.normal(scale=0.5, size=5)))

with pm.Model() as model:
    a = pm.Normal("a", 0, 2)
    b = pm.Normal("b", 0, 1, shape=5)
    pm.Poisson("y", mu=pm.math.exp(a + X @ b), observed=y)

idata = sample(model, chains=4, tune=1000, draws=1000, random_seed=1)
```

The first call takes a couple of seconds longer than later ones: the model is turned into
Mojo code and compiled, and the result is cached for the next run.

`idata` is the same kind of object `pm.sample` returns (an ArviZ `DataTree`), so the usual
tools work on it:

```python
import arviz_stats as azs
print(azs.summary(idata))                     # means, sds, R-hat, ESS
print(idata.attrs["sampling_time"], "s")      # sampling time, compile excluded
```

`idata["sample_stats"]` has the per-draw statistics `pm.sample` reports (`diverging`,
`energy`, `lp`, `step_size`, `tree_depth`, ...), so `azs.bfmi(idata)` and ArviZ's energy
plot work.

## Switch an existing `pm.sample` call

`sample` takes `pm.sample`'s arguments, so an existing call keeps working when you change
the function and nothing else:

```python
from pytensor_mojo.sample import sample

with model:
    # was: idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=1, ...)
    idata = sample(draws=1000, tune=1000, chains=4, random_seed=1,
                   target_accept=0.9, var_names=["a", "b"],
                   initvals={"a": 1.0}, idata_kwargs={"log_likelihood": True})
```

The result is laid out like `pm.sample`'s, and the same convergence warnings are logged.
What is different:

- There is no `pm.sample(nuts_sampler="mojo")`: PyMC has no way to add a sampler by name.
- Without a seed the result is reproducible (seed 1). Pass `random_seed=None` for a fresh
  seed each run.
- `initvals` must be one dict for all chains.
- There is no progress bar, and warmup draws are not returned.

Every argument is in the [Python API](reference/api.md).

## Check it against PyMC

The project's tests compare every supported model with PyMC, but it is worth checking your
own model once:

```python
ref = pm.sample(model=model, chains=4, tune=1000, draws=1000, random_seed=1,
                nuts_sampler="pymc")
print(azs.summary(ref))
```

`nuts_sampler="pymc"` asks for PyMC's own sampler; without it, PyMC uses nutpie when nutpie
is installed, as it is here.

The posterior means should agree within their Monte Carlo error (the `mcse_mean` column),
and R-hat should be close to 1.00 for both.

## If something goes wrong

**The model does not compile.** `sample` raises `NotImplementedError` naming the first
operation it cannot compile, for example `MojoND: unsupported op Eigh`. Check
[What's supported](reference/supported.md), and keep using `pm.sample` for that model:
nothing in your model needs to change.

**Divergences or high R-hat.** pytensor-mojo uses the same NUTS as nutpie, so the usual
remedies apply: a non-centered parameterization, a higher `target_accept`, more `tune`
steps, or `mass_matrix="low_rank"` for strongly correlated posteriors. The default mass-matrix
estimate falls back to the draw-based one by itself when it breaks down (flat exponential
tails, #29); `mass_matrix="draw"` uses the draw-based estimate from the start.

**`mojo-nuts not found`.** The sampler comes inside the wheel: reinstall with
`pip install --force-reinstall pytensor-mojo`. In a source checkout, run
`pixi run build-sampler`.

**`mojo compiler not found`.** Run `pip install mojo-compiler` in the same Python
environment.

**`unable to find suitable c compiler`.** Install a C compiler: `xcode-select --install` on
macOS, `sudo apt-get install gcc libc6-dev` on Debian or Ubuntu.

**Results differ from SciPy by about 1e-9, but not from PyMC.** PyTensor stores Python
floats such as the `5.0` in `pm.Normal("mu", 0, 5.0)` as float32. Write `np.float64(5.0)`
when you need exact constants.
