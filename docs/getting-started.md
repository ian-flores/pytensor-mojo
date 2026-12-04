# Getting started

This page takes you from a fresh install to a sampled PyMC model, checked against PyMC, in
about ten minutes.

## Check that your machine can run it

pytensor-mojo has only been built and tested on **macOS with Apple Silicon** (M1 or later).
You need:

| What | Why | Version tested |
|---|---|---|
| [pixi](https://pixi.sh) | installs Mojo, Python, PyMC and everything else into a project-local environment | 0.85 |
| Rust (`cargo`) | builds the sampler (only when installing from source) | 1.92 |
| Xcode command-line tools (`xcode-select --install`) | provide the linker Mojo uses | 16 or later |

You do not need to install Mojo or PyMC yourself: pixi does it (Mojo 1.2, Python 3.12,
PyMC 6.4, PyTensor 3.3, nutpie).

## Install

Mojo is not on PyPI, so it always comes from conda (the `https://conda.modular.com/max`
channel), through pixi or conda. pytensor-mojo itself is a normal Python package: `pip
install` puts the Python code and a ready-built `mojo-nuts` sampler (macOS arm64) into the
environment. It is not on PyPI yet, so install it from a clone (this builds the sampler,
which needs Rust once) or from a wheel built with `maturin build --release`.

### Into your own project

```bash
pixi init my-project && cd my-project
pixi workspace channel add https://conda.modular.com/max
pixi add "mojo>=1.2,<1.3" "python=3.12.*" "pymc>=6.4,<7" pip
git clone https://github.com/ian-flores/pytensor-mojo.git ../pytensor-mojo
pixi run python -m pip install ../pytensor-mojo     # or: pip install pytensor_mojo-*.whl
pixi run python my_script.py                        # from any directory
```

`pip` installs `mojo-nuts` into the environment's `bin/`, where `pytensor_mojo.sample` finds
it; compiled models are cached in `~/Library/Caches/pytensor-mojo`. A plain venv made from the
pixi or conda Python (`python -m venv --system-site-packages`) also works: `mojo` is found in
the base environment even when it is not on `PATH`.

### From a source checkout (for development)

```bash
git clone https://github.com/ian-flores/pytensor-mojo.git
cd pytensor-mojo
pixi install            # create the environment
pixi run build-sampler  # build the sampler
```

Without `pip install`, run your scripts from the repository root with `PYTHONPATH=.`:

```bash
PYTHONPATH=. pixi run python my_script.py
```

Optional: `pixi run test` runs the full test suite (about 7 minutes) and confirms everything
works on your machine.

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

**`mojo-nuts not found`.** The sampler is not built: run `pixi run build-sampler`.

**`mojo compiler not found`.** Mojo is not on PyPI: install it from the
`https://conda.modular.com/max` conda channel (`pixi add mojo`).

**Results differ from SciPy by about 1e-9, but not from PyMC.** PyTensor stores Python
floats such as the `5.0` in `pm.Normal("mu", 0, 5.0)` as float32. Write `np.float64(5.0)`
when you need exact constants.
