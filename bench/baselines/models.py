"""The eight baseline models (issue #89): PyMC model, hand-written Stan program and Stan data.

The PyMC models come from the existing builders, which stay the source of truth:

  hier_regression        pytensor_mojo/hlr_ref.py          N=10,000, G=20, K=5
  poisson_glm            bench/phase4_sampling.py          N=10,000, K=5
  robust_studentt        bench/phase4_sampling.py          N=5,000, K=3, nu free
  beta_binomial          bench/phase4_sampling.py          G=200
  eight_schools          pytensor_mojo/eight_schools_ref.py  non-centered, half-Cauchy tau
  poisson_glm_large      bench/launch_models.py            N=1,000,000, K=10
  hier_regression_large  bench/launch_models.py            N=1,000,000, G=200, K=10
  geo_mmm_large          bench/launch_models.py            G=50, T=156, C=6, L=12

The Stan data is generated here with the same random-number calls as those builders. A slip
would show up in bench/baselines/check_stan.py: the log-density difference between Stan and
PyMC would then change from point to point.

``build(name, **size)`` returns a ``Baseline``; ``size`` overrides the data size (used to
check the large models at a reduced size).
"""
from __future__ import annotations

import dataclasses
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAN_DIR = HERE / "stan"
for p in (str(ROOT), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)


@dataclasses.dataclass
class Baseline:
    name: str
    model: object            # pymc.Model
    stan_file: pathlib.Path
    stan_data: dict
    size: dict               # the size arguments used


# ---------------------------------------------------------------- data, as the PyMC builders draw it
def _poisson_data(N, K, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(N, K))
    beta = r.normal(scale=0.5, size=K)
    y = r.poisson(np.exp(1.0 + X @ beta))
    return {"N": N, "K": K, "X": X, "y": y.astype(int)}


def _robust_data(N, K, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(N, K))
    beta = r.normal(size=K)
    y = 0.5 + X @ beta + 0.7 * r.standard_t(3, size=N)
    return {"N": N, "K": K, "X": X, "y": y}


def _beta_binomial_data(G, seed=0):
    r = np.random.default_rng(seed)
    n = r.integers(5, 60, size=G)
    p = r.beta(2.0, 5.0, size=G)
    y = r.binomial(n, p)
    return {"G": G, "n": n.astype(int), "y": y.astype(int)}


def _hier_data(N, G, K, seed=0):
    from pytensor_mojo import hlr_ref
    d = hlr_ref.make_data(N=N, G=G, K=K, seed=seed)
    return d, {"N": N, "G": G, "K": K, "X": d["X"], "y": d["y"], "g": (d["g"] + 1).astype(int)}


def _mmm_stan_data(G, T, C, L, seed=0):
    import launch_models
    d = launch_models.mmm_data(G, T, C, L, seed)
    # xl[g, t, l, c] -> xl[c][(g, t) row, l], rows region-major as in the Stan program
    xl = np.ascontiguousarray(d["xl"].transpose(3, 0, 1, 2).reshape(C, G * T, L))
    gi, ti = np.meshgrid(np.arange(G), np.arange(T), indexing="ij")
    return {"G": G, "T": T, "C": C, "L": L, "xl": xl, "F": d["F"], "trend": d["trend"], "y": d["y"].reshape(G * T),
                "gi": (gi.reshape(-1) + 1).astype(int), "ti": (ti.reshape(-1) + 1).astype(int)}


# ---------------------------------------------------------------- the eight models
def hier_regression(N=10_000, G=20, K=5):
    from pytensor_mojo import hlr_ref
    d, sd = _hier_data(N, G, K)
    return hlr_ref.build_model(d), "hier_regression.stan", sd


def poisson_glm(N=10_000, K=5):
    import phase4_sampling
    return phase4_sampling.poisson_glm(N=N, K=K), "poisson_glm.stan", _poisson_data(N, K)


def robust_studentt(N=5000, K=3):
    import phase4_sampling
    return phase4_sampling.robust_regression(N=N, K=K), "robust_studentt.stan", _robust_data(N, K)


def beta_binomial(G=200):
    import phase4_sampling
    return phase4_sampling.beta_binomial(G=G), "beta_binomial.stan", _beta_binomial_data(G)


def eight_schools():
    from pytensor_mojo import eight_schools_ref as es8
    return es8.build_model(), "eight_schools.stan", {"J": es8.J, "y": es8.Y, "sigma": es8.SIGMA}


def poisson_glm_large(N=1_000_000, K=10):
    import launch_models
    return launch_models.poisson_glm(N=N, K=K), "poisson_glm.stan", _poisson_data(N, K)


def hier_regression_large(N=1_000_000, G=200, K=10):
    import launch_models
    _, sd = _hier_data(N, G, K)
    return launch_models.hier_regression(N=N, G=G, K=K), "hier_regression.stan", sd


def geo_mmm_large(G=50, T=156, C=6, L=12):
    import launch_models
    return launch_models.geo_mmm(G=G, T=T, C=C, L=L), "geo_mmm.stan", _mmm_stan_data(G, T, C, L)


MODELS = {f.__name__: f for f in (hier_regression, poisson_glm, robust_studentt, beta_binomial, eight_schools,
                                  poisson_glm_large, hier_regression_large, geo_mmm_large)}
SMALL = ["hier_regression", "poisson_glm", "robust_studentt", "beta_binomial", "eight_schools"]
LARGE = ["poisson_glm_large", "hier_regression_large", "geo_mmm_large"]
# reduced sizes for checking the large Stan programs quickly (launch_models' "small" sizes)
REDUCED = {"poisson_glm_large": {"N": 10_000, "K": 10}, "hier_regression_large": {"N": 10_000, "G": 200, "K": 10},
           "geo_mmm_large": {"G": 5, "T": 104, "C": 4, "L": 8}}


def build(name, **size):
    model, stan, data = MODELS[name](**size)
    return Baseline(name=name, model=model, stan_file=STAN_DIR / stan, stan_data=data, size=size)
