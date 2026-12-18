# Get started

This page takes you from nothing installed to a sampled PyMC model, checked against PyMC.
It takes about five minutes.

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

On an Intel Mac, on Windows, or on Linux with an older glibc (Ubuntu 20.04, Debian 11),
`pip` cannot install pytensor-mojo, because the Mojo compiler does not run there. Use the
Docker image instead: see [Supported platforms and Docker](platforms.md). On Windows,
WSL 2 with Ubuntu 22.04 or newer also works with plain `pip`.

The C compiler is the only thing `pip` cannot install for you. If it is missing, the first
call to `sample` stops with a message that names the command above.

To sample on an NVIDIA GPU, install the extra: `pip install "pytensor-mojo[gpu]"`
([GPU guide](gpu.md)).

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

The first call takes a few seconds longer than later ones: the model is turned into Mojo
code and compiled. The compiled model is cached, so the next run of the same model starts
sampling in under a second.

`idata` is the same kind of object `pm.sample` returns (an ArviZ `DataTree`), so the usual
tools work on it:

```python
import arviz_stats as azs
print(azs.summary(idata))                     # means, sds, R-hat, ESS
print(idata.attrs["sampling_time"], "s")      # sampling time, compile excluded
```

If the chains did not converge, `sample` logs the same warnings `pm.sample` does
(divergences, high R-hat, low effective sample size).

## Check it against PyMC

The project's tests compare every supported model with PyMC, but it is worth checking your
own model once:

```python
ref = pm.sample(model=model, chains=4, tune=1000, draws=1000, random_seed=1,
                nuts_sampler="pymc")
print(azs.summary(ref))
```

`nuts_sampler="pymc"` asks for PyMC's own sampler. Without it, PyMC uses nutpie when nutpie
is installed.

The posterior means should agree within their Monte Carlo error (the `mcse_mean` column),
and R-hat should be close to 1.00 for both.

## Next

- [Sampling a model](guide/sampling.md): switching existing `pm.sample` calls, the options,
  predictions, model comparison and saving results.
- [Will my model run?](reference/supported.md): what compiles and what does not.
- [Troubleshooting](guide/troubleshooting.md): error messages and sampling problems.
