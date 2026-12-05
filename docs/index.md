---
template: home.html
title: Home
---

## What it is

[PyMC](https://www.pymc.io) models are sampled with an algorithm called NUTS, which
evaluates the model's log-probability and gradient tens of thousands of times per run.
pytensor-mojo compiles that function to native code with [Mojo](https://www.modular.com/mojo)
and samples it with the same NUTS implementation [nutpie](https://github.com/pymc-devs/nutpie)
uses. You keep your PyMC model and change one function call:

```python
from pytensor_mojo.sample import sample

idata = sample(model, chains=4, tune=1000, draws=1000)   # instead of pm.sample(...)
```

## How fast is it?

<figure class="ds-figure" markdown>
--8<-- "fig-seconds.svg"
<figcaption>Time to sample 4 chains of 1000 warmup + 1000 draws, compile time excluded. Median of 5 runs on an Apple M1 Pro. Lower is better.</figcaption>
</figure>

- **Models with thousands of observations: 2x to 5.5x faster than nutpie** on this laptop,
  1.6x to 7.9x on Linux servers.
- **Small models: about the same as nutpie**, because the sampler's own work dominates.
- Across 196 sampler calls from PyMC's example notebooks, the median is 2.1x faster than
  nutpie and 23x faster than PyMC's own sampler.

Details, and the cases where it is slower: [Benchmarks](benchmarks.md).

## Does it give the same answers?

Yes, where it runs. The compiled function matches PyMC's to 10 significant digits on every
model tested, and 184 of 199 sampler calls from PyMC's example notebooks reproduce PyMC's
posterior. The other 15 are almost all models that no sampler converges on.
[The evidence](benchmarks.md#does-it-give-the-same-answers-as-pymc).

## Is it for you?

| | |
|---|---|
| **Good fit** | Continuous PyMC models sampled with NUTS: GLMs, hierarchical models, mixtures, Gaussian processes, time series and simple ODEs, especially with a lot of data |
| **Not supported** | Discrete parameters, samplers other than NUTS, variational inference, minibatching. [What's supported](reference/supported.md) |
| **Where it runs** | Apple Silicon Macs, and Linux on x86-64 or ARM64. Experimental: models with 100,000 or more rows can evaluate on an NVIDIA GPU ([results](benchmarks.md#gpus)) |

## Status

An experimental research prototype by a single maintainer, not part of PyMC, with no stable
API. It is tested on an Apple M1 Pro laptop and on Linux x86-64 and ARM64 servers; most
numbers on this site come from the laptop. Sampling with the model evaluated on a GPU is new
and covers only some models ([what works](benchmarks.md#gpus)).

Next: [get started](getting-started.md), or read the [benchmarks](benchmarks.md).
