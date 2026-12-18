# Finite discrete latent variables

NUTS follows gradients, so its state must be continuous. A model with a small, finite set of
possible categories can either sum over them before sampling or update them separately.
Both approaches require at least one continuous unknown. Observed integer data, such as
counts in a Poisson regression, need no special handling.

## Sum over the categories

Install `pymc-extras` alongside the package. The repository's `gallery` environment includes
version 0.17. This mixture has one of three component labels for each observation.

```python
import pymc as pm
from pymc_extras.marginal import marginalize, recover
from pytensor_mojo.sample import sample

with pm.Model() as model:
    x = pm.Normal("x")
    z = pm.Categorical("z", p=[0.25, 0.5, 0.25], shape=3)
    pm.Normal("y", x + z, 1, observed=[0.2, 0.1, 1.7])

continuous = marginalize(model, ["z"])
fit = sample(continuous, random_seed=107)
recover(fit, model=continuous, random_seed=108)
print(fit.posterior["z"].mean(("chain", "draw")))
```

`marginalize` constructs a new model. For each retained draw of `x`, `recover` samples the
labels from their conditional distribution and adds them to `posterior`. Earlier versions
of pymc-extras called this function `recover_marginals`. Use the marginalized model in both
calls. Summing out a label often improves mixing. The cost grows with its support, and
pymc-extras can only sum out graphs it recognizes.

## Update the categories with Gibbs

For the original model, use the experimental CPU sampler. It needs no pymc-extras.

```python
joint = sample(model, discrete="gibbs", random_seed=107)
print(joint.posterior["z"].mean(("chain", "draw")))
```

- Each chain uses NUTS for the continuous variables conditional on the current labels,
  then draws each discrete coordinate given all other variables in model order. The
  generated Mojo function scores all values of a coordinate in one call. It evaluates only
  log-probability factors that depend on that discrete tensor. Each chain needs eight
  bytes per possible value of the largest support for its scores. Each factor can still
  involve the entire dataset. Large vectors of labels can therefore be expensive.
- The supports currently recognized are Bernoulli, Categorical with a fixed category count,
  DiscreteUniform with fixed scalar bounds, Binomial and BetaBinomial with a fixed scalar
  number of trials, and HyperGeometric with fixed scalar population and sample counts.
  Bounds must be integers with absolute values below `2**53` so draws are represented
  exactly in the float64 output buffer. Each operation in the model must also
  [compile](../reference/supported.md). Use `initvals` to supply a valid starting
  assignment when the default has zero probability.
  Models with hard constraints can get stuck if single-coordinate moves cannot connect
  different assignments. Check multiple chains and compare with marginalization if possible.
- During warmup the driver adapts the step size by dual averaging across sweeps. After the
  first half of warmup it updates the diagonal metric from continuous draw variances
  (at least 25 draws required), then retunes the step size. Both stay fixed for retained
  draws. Jitter applies only to continuous initial values. The low-rank metric and
  gradient-based mass-matrix guard are unavailable.
- `sample_stats.lp` uses the returned joint draw. Energy, acceptance and tree statistics
  describe the NUTS trajectory immediately before the discrete update. Each new trajectory
  recomputes logp and gradient at the new discrete state.

For unbounded counts, such as a latent Poisson, or explicitly specified Metropolis steps,
use `pm.sample`.

## Examples and checks

[The comparison script](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/discrete.py)
contains a mixture, a change point, a site occupancy model and the Beta-Binomial example
from the PyMC compound-step notebook. The tests compare log probabilities, gradients and
posterior draws with PyMC and recovered samples with nutpie. Run them and the separate
single-chain timing comparison in a checkout.

```bash
pixi run -e gallery test-discrete
PYTHONPATH=. pixi run python bench/discrete.py --reps 5
```

The [original gallery census](../benchmarks-full.md#how-much-of-pymc-does-it-cover) placed 12 notebooks in tier C.
Only `sampling_compound_step` has a call suitable for this substitution. Its initial example
uses a Bernoulli to select 10 or 15 Binomial trials. Its other cells explicitly demonstrate
Metropolis transitions and require PyMC. Of the remaining eleven, four use BART,
`gaussian_process` and `bayesian_neural_network_advi` use `pm.fit`, and five have no recorded
sampling calls (`dimensionality`, `GP-MeansAndCovs`, `GP-smoothing`,
`02-The_Garden_of_Forking_Data`, `20-Horoscopes`). The census describes the original
notebooks as written.

## Exploratory timing

Median seconds for one chain, 1,000 tuning steps and 1,000 retained draws, over five
runs per sampler on a shared Apple M1 Pro. Each call includes setup and conversion to
a DataTree, with compiler caches warmed. Other tasks were active, so these
[records](https://github.com/ian-flores/pytensor-mojo/blob/main/bench/discrete_timings.jsonl)
are a check of the benchmark procedure. They do not establish a speedup or measure
effective samples per second.

| Model | NUTS + Gibbs (s) | PyMC compound step (s) | PyMC discrete step |
|---|---:|---:|---|
| Mixture | 0.254 | 1.160 | CategoricalGibbsMetropolis |
| Change point | 0.298 | 0.923 | Metropolis |
| Occupancy | 0.341 | 0.889 | BinaryGibbsMetropolis |
| Compound-step notebook | 0.439 | 1.373 | BinaryGibbsMetropolis |
