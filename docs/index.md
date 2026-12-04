---
template: home.html
title: Home
---

## What this is

[PyMC](https://www.pymc.io) is a Python library for Bayesian statistics. You describe a
model, and PyMC draws samples from its posterior with an algorithm called NUTS. Each NUTS
step evaluates the model's log-probability and its gradient, often thousands of times per
second, so that function decides how long sampling takes.

pytensor-mojo turns that function into native code written in
[Mojo](https://www.modular.com/mojo) and runs NUTS on it, from the same sampler core that
[nutpie](https://github.com/pymc-devs/nutpie) uses. You keep writing ordinary PyMC models;
one function call samples them.

**Who it is for:** people who sample PyMC models with a lot of data on an Apple Silicon Mac
(the only platform tested so far), and anyone curious about Mojo as a compile target for statistics. It is an
experimental, single-maintainer project, not part of PyMC.

## Does it work?

**Does it give the same answers as PyMC?** Yes, where it runs. Across 199 sampler calls
from PyMC's own example gallery, 183 produce the same posterior as PyMC. Of the other 16, one
is a sampler problem that nutpie has too; the rest are models no sampler handles well, plus
one time-out. [Results](results.md)

**Is it faster?** On models with a lot of data, 2x to 5.5x faster than nutpie. On small
models it is about as fast, sometimes slower. [How fast is it?](results.md#how-fast-is-it)

**Will my model run?** Most common likelihoods, priors, GLMs, hierarchical models, Gaussian
processes and simple ODEs do. Discrete variables and non-NUTS samplers do not.
[Supported distributions and ops](reference/supported.md)

New to the terms used on this site? See the [glossary](glossary.md).

<figure class="ds-figure" markdown>
--8<-- "fig-speedup.svg"
<figcaption>Sampling speedup over nutpie (numba backend) at equal settings, 4 chains, median of 5 runs, on an Apple M1 Pro. <a href="results/#how-fast-is-it">The numbers</a>.</figcaption>
</figure>

## Example

```python
import numpy as np
import pymc as pm
from pytensor_mojo.sample import sample

y = np.random.default_rng(0).normal(3.0, 2.0, size=200)
with pm.Model() as model:
    mu = pm.Normal("mu", np.float64(0), np.float64(10))
    sigma = pm.HalfNormal("sigma", np.float64(5))
    pm.Normal("y", mu, sigma, observed=y)

idata = sample(model, chains=4, tune=1000, draws=1000, seed=1)   # an ArviZ DataTree
print(idata["posterior"]["mu"].mean().item())
```

## Status

This is an experimental research prototype with no stable API. It has been built and
benchmarked only on macOS with Apple Silicon. Read
[Limitations and roadmap](limitations.md) before relying on it.

## Where to go next

- [Getting started](getting-started.md): install, build, and sample a first model.
- [Results](results.md): what has been measured, in plain words.
- [How it works](concepts.md): how a PyMC model becomes native code.
