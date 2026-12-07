---
template: home.html
title: Home
---

pytensor-mojo is a drop-in replacement for `pm.sample`. It compiles your
[PyMC](https://www.pymc.io) model to native code with
[Mojo](https://www.modular.com/mojo) and samples it with NUTS. Your model code does not
change, and you get back the same kind of result.

## Install

```bash
pip install pytensor-mojo
```

This installs everything, PyMC and the Mojo compiler included. You need Python 3.12 or later
on an Apple Silicon Mac or on Linux (x86-64 or ARM64), and a C compiler.
[Full requirements](getting-started.md#what-your-machine-needs).

## Use

Call `sample` where you would call `pm.sample`:

```python
import numpy as np
import pymc as pm
from pytensor_mojo.sample import sample

y = np.random.default_rng(0).normal(3.0, 2.0, size=200)

with pm.Model() as model:
    mu = pm.Normal("mu", 0, 10)
    sigma = pm.HalfNormal("sigma", 5)
    pm.Normal("y", mu, sigma, observed=y)

    idata = sample(draws=1000, tune=1000, chains=4, random_seed=1)   # was: pm.sample(...)
```

`idata` works with ArviZ and with `pm.sample_posterior_predictive`, as the result of
`pm.sample` does. [Get started](getting-started.md) walks through a first model, and
[Sampling a model](guide/sampling.md) covers the options and what to do with the result.

## Is it for you?

| | |
|---|---|
| **Good fit** | Continuous PyMC models sampled with NUTS: GLMs, hierarchical models, mixtures, Gaussian processes, time series and simple ODEs. The more data the model has, the more you gain. |
| **Little to gain** | Models with a handful of observations. They already sample in a fraction of a second. |
| **Not supported** | Discrete parameters, samplers other than NUTS, variational inference, minibatching, Windows and Intel Macs. [Will my model run?](reference/supported.md) |

If a model uses something pytensor-mojo cannot compile, `sample` says what it is and you can
keep using `pm.sample` for that model.

## How much faster?

On models with thousands of observations, sampling takes 2 to 5 times less time than with
[nutpie](https://github.com/pymc-devs/nutpie), the fastest sampler PyMC ships with. Small
models take about the same time. The posteriors agree with PyMC's.
[Benchmarks](benchmarks.md) has the numbers.

## Status

An experimental project by a single maintainer. It is not part of PyMC, and its API may
change between releases. Check a new model against `pm.sample` once
([how](getting-started.md#check-it-against-pymc)) before you rely on it. Please report
problems on [GitHub](https://github.com/ian-flores/pytensor-mojo/issues).
