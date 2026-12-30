# Sampling a model

`pytensor_mojo.sample.sample` does what `pm.sample` does: it takes a PyMC model, runs NUTS,
and returns the draws. This page covers how to call it, the options you are likely to need,
and what to do with the result.

The examples use this model, a Poisson regression with 10,000 rows:

```python
import numpy as np
import pymc as pm
from pytensor_mojo.sample import sample

rng = np.random.default_rng(0)
X = rng.normal(scale=0.3, size=(10_000, 5))
y = rng.poisson(np.exp(1.0 + X @ rng.normal(scale=0.5, size=5)))

with pm.Model(coords={"predictor": list("abcde")}) as model:
    X_data = pm.Data("X", X)
    a = pm.Normal("a", 0, 2)
    b = pm.Normal("b", 0, 1, dims="predictor")
    pm.Poisson("y", mu=pm.math.exp(a + X_data @ b), observed=y,
               shape=X_data.shape[0])
```

## Calling `sample`

Pass the model, or call it inside the model context. Both do the same thing:

```python
idata = sample(model, draws=1000, tune=1000, chains=4, random_seed=1)

with model:
    idata = sample(draws=1000, tune=1000, chains=4, random_seed=1)
```

The first call for a model compiles it, which takes a few seconds. The compiled model is
cached on disk, so later calls, in this or any other Python session, go straight to sampling.
See [Compile time and the cache](#compile-time-and-the-cache).

### Switching from `pm.sample`

`sample` accepts `pm.sample`'s arguments, so you can change the function name and leave the
rest of the call alone:

```python
with model:
    # was: idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=1, ...)
    idata = sample(draws=1000, tune=1000, chains=4, random_seed=1,
                   target_accept=0.9, var_names=["a", "b"],
                   initvals={"a": 1.0}, idata_kwargs={"log_likelihood": True})
```

What is different from `pm.sample`:

- You call `sample` directly. `pm.sample(nuts_sampler="mojo")` does not exist, because PyMC
  has no way to register a new sampler name.
- Without `random_seed` the seed is 1, so two runs give the same draws. Pass
  `random_seed=None` to get a fresh seed on every run.
- With low-rank adaptation or Gibbs updates, `initvals` must be one dict for all chains.
- There is no progress bar.
- Warmup draws are not returned.
- Arguments that only apply to PyMC's own sampler (`step`, `n_init`, `mp_ctx` and similar)
  are ignored with a warning. `callback` and `trace` are rejected.

### Starting chains at different points

For continuous models with the default diagonal adaptation or `mass_matrix="draw"`,
pass one dictionary per chain. For example, start the intercept of the Poisson model
above at three different values and use PyMC's default point for the last chain.

```python
idata = sample(model, chains=4, cores=2, random_seed=1, init="adapt_diag",
               initvals=[{"a": -1.0}, {"a": 0.0}, {"a": 1.0}, None])
```

The order follows the chain index even when two chains share a worker. Give values
in the variable's original space. PyMC fills in omitted variables and applies the
transforms. Use `init="adapt_diag"` for exact starts. The default adds independent
jitter to each transformed point. A single dictionary still sets the same starting
point for all chains.

## Options

| Argument | Default | What it does |
|---|---|---|
| `draws` | 1000 | Draws kept per chain. |
| `tune` | 1000 | Warmup draws per chain. They are used to adapt the sampler and then discarded. |
| `chains` | 4 | Number of chains. |
| `cores` | same as `chains` | Number of threads. Each chain runs on one thread. |
| `random_seed` | 1 | An integer, a NumPy `Generator`, or `None` for a fresh seed. |
| `target_accept` | 0.8 | Raise it (0.9, 0.95, 0.99) when the sampler reports divergences. Sampling gets slower. |
| `maxdepth` | 10 | Maximum tree depth: at most about 2^`maxdepth` gradient evaluations per draw. |
| `mass_matrix` | `"diag"` | `"diag"`: diagonal, the same adaptation nutpie uses. `"draw"`: diagonal, the adaptation PyMC and Stan use. `"low_rank"`: for posteriors with strongly correlated parameters. |
| `init` | `"jitter+adapt_diag"` | Where chains start. Also `"adapt_diag"` (no jitter) and `"uniform"`. |
| `initvals` | none | One dict of starting values by variable name, or [one per chain](#starting-chains-at-different-points). |
| `var_names` | all | Keep only these variables in the result. |
| `idata_kwargs` | none | `{"log_likelihood": True}` adds pointwise log-likelihoods, which model comparison needs. |
| `device` | `"cpu"` | `"gpu"` runs the model's loops over the data on a GPU. See [Sampling on a GPU](../gpu.md). |

Every argument is described in the [Python API](../reference/api.md).

## The result

`sample` returns an ArviZ `DataTree` with the same groups `pm.sample` produces:

| Group | Contents |
|---|---|
| `posterior` | The draws of every free variable and `pm.Deterministic`, with the model's coords and dims. |
| `sample_stats` | One value per draw of `diverging`, `tree_depth`, `step_size`, `energy`, `lp`, `acceptance_rate` and the other statistics `pm.sample` reports. |
| `observed_data`, `constant_data` | The model's observed values and `pm.Data`. |
| `log_likelihood` | Only with `idata_kwargs={"log_likelihood": True}`. |

```python
import arviz_stats as azs

print(azs.summary(idata))                               # mean, sd, R-hat, ESS per parameter
print(int(idata["sample_stats"]["diverging"].sum()))    # number of divergent draws
print(idata.attrs["sampling_time"])                     # seconds spent sampling, compile excluded
```

After sampling, `sample` runs PyMC's convergence checks and logs the same warnings
`pm.sample` does: divergences, R-hat above 1.01, low effective sample size and draws that
reached the maximum tree depth. Pass `quiet=True` to silence them. What to do about each
one is in [Troubleshooting](troubleshooting.md#the-sampler-warns-about-divergences-or-high-r-hat).

## Posterior predictive draws and predictions

PyMC's own functions take the result as they take `pm.sample`'s:

```python
with model:
    pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=1)
# idata now has a posterior_predictive group
```

To predict for new data, replace the `pm.Data` and ask for predictions:

```python
X_new = rng.normal(scale=0.3, size=(50, 5))

with model:
    pm.set_data({"X": X_new})
    pred = pm.sample_posterior_predictive(idata, predictions=True, random_seed=1)

pred["predictions"]["y"].shape      # (4, 1000, 50): chains, draws, new rows
```

These steps run in PyMC, not in compiled Mojo code, and take as long as they do after
`pm.sample`.

## Comparing models

Ask for the pointwise log-likelihood when you sample, then use ArviZ:

```python
idata = sample(model, random_seed=1, idata_kwargs={"log_likelihood": True})
print(azs.loo(idata))
```

## Saving and plotting

`pip install pytensor-mojo` does not install a NetCDF library or matplotlib. Install them
when you need them:

```bash
pip install h5netcdf matplotlib
```

```python
import xarray as xr
import arviz_plots as azp

idata.to_netcdf("fit.nc")               # save
idata = xr.open_datatree("fit.nc")      # load, in a later session

azp.plot_trace_dist(idata)              # trace and density of every parameter
```

## Compile time and the cache

| | Time for the model on this page, on a laptop |
|---|---|
| First call: generate Mojo code, compile, sample | about 7 seconds |
| Later calls: load the compiled model, sample | under 1 second |

Compiled models are kept in `~/Library/Caches/pytensor-mojo` on macOS and
`~/.cache/pytensor-mojo` on Linux. Set the environment variable `PYTENSOR_MOJO_CACHE` to
use another directory. The directory is safe to delete: models are compiled again when
needed.

A model is compiled again when its structure changes, or when a `pm.Data` array changes
size.

## When a model cannot be compiled

`sample` raises `NotImplementedError` and names the first operation it cannot compile:

```text
NotImplementedError: MojoND: unsupported op Eigh{...} (Eigh)
```

This happens before any sampling, within a second or two. Nothing in your model has to
change: call `pm.sample` for that model. [Will my model run?](../reference/supported.md)
lists what is and is not supported, and
[Troubleshooting](troubleshooting.md#my-model-does-not-compile) shows how to list every
unsupported operation in a model at once.

For a finite discrete unknown such as a `pm.Bernoulli` indicator, either sum it out first
or use the experimental `sample(model, discrete="gibbs")` CPU sampler. See
[Finite discrete latent variables](discrete.md) for examples and restrictions. NUTS alone
still raises `NotImplementedError` naming the discrete variables.
