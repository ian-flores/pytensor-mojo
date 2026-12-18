"""Small NUTS + Gibbs comparisons (#107), including warmup and initialization.

    PYTHONPATH=. pixi run python bench/discrete.py --reps 5

Each timed call includes compilation and DataTree conversion. Warm the compiler
caches before measurement and alternate execution order. Use one process and
one chain to avoid timing Python worker startup.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from nuts_bench.runners import cpu_name
from pytensor_mojo.sample import sample

MODELS = ("mixture", "changepoint", "occupancy", "gallery")


def model_for(kind):
    """The last example is the model in PyMC's sampling_compound_step notebook."""
    with pm.Model() as m:
        if kind == "mixture":
            x = pm.Normal("x")
            z = pm.Categorical("z", p=[0.25, 0.5, 0.25], shape=3)
            pm.Normal("y", x + z, 1, observed=[0.2, 0.1, 1.7])
        elif kind == "changepoint":
            x = pm.Normal("x")
            z = pm.DiscreteUniform("z", lower=1, upper=3)
            pm.Normal("y", pt.switch(pt.arange(4) < z, x, -x), 1, observed=[0.2, 1.0, -0.5, -0.4])
        elif kind == "occupancy":
            p = pm.Beta("p", 2, 2)
            z = pm.Bernoulli("z", p=p, shape=3)
            pm.Bernoulli("y", p=z * np.float64(0.6), observed=[0, 1, 0])
        elif kind == "gallery":
            n = pm.Data("n", np.asarray([10, 15]))
            p = pm.Beta("p", 1.0, 1.0)
            z = pm.Bernoulli("z", 0.5)
            pm.Binomial("k", p=p, n=n[z], observed=4)
        else:
            raise ValueError(kind)
    return m


def compound(model, **kwargs):
    """PyMC NUTS plus a Metropolis-within-Gibbs transition."""
    with model:
        step = {"bernoulli": pm.BinaryGibbsMetropolis, "categorical": pm.CategoricalGibbsMetropolis,
                "discrete_uniform": pm.Metropolis}[model["z"].owner.op.name]
        return pm.sample(step=pm.step_methods.CompoundStep([pm.NUTS(vars=model.continuous_value_vars),
                                              step(vars=[model["z"]])]), **kwargs)


def bench(kind, args):
    model = model_for(kind)
    durations = {"mojo": [], "pymc": []}
    for i in range(args.reps + 1):
        kwargs = {"draws": args.draws, "tune": args.tune, "random_seed": args.seed + i,
                  "chains": 1, "cores": 1, "progressbar": False, "compute_convergence_checks": False}
        for backend in (list(durations) if i % 2 else reversed(durations)):
            start = time.perf_counter()
            if backend == "pymc":
                result = compound(model, **kwargs)
            else:
                result = sample(model, discrete="gibbs", **kwargs)
            elapsed = time.perf_counter() - start
            if not all(np.isfinite(v).all() for v in result.posterior.data_vars.values()):
                raise RuntimeError(f"{backend} returned non-finite draws")
            if i:
                durations[backend].append(elapsed)
    return {"model": kind, "seconds": durations, "median": {k: statistics.median(v)
                                                            for k, v in durations.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=107)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    for kind in args.model or MODELS:
        print(json.dumps({"cpu": cpu_name(), "settings": vars(args), **bench(kind, args)}), flush=True)
