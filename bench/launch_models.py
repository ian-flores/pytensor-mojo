"""Models for the two launch benchmarks (bench/end_to_end.py and bench/large_models.py).

Small models are the ones a typical notebook fits in well under a second; large models are
the ones people wait for. Every builder takes its size as arguments, so the tests can build
the large models at toy sizes.

  * eight_schools            8 observations, 10 parameters
  * poisson_glm              Poisson regression with a log link, N rows by K predictors
  * hier_regression          varying-intercept linear regression, N rows in G groups
  * geo_mmm                  media mix model: G regions by T weeks by C channels, geometric
                             adstock over L weeks, saturation, per-region channel effects
"""
import numpy as np
import pymc as pm
import pytensor.tensor as pt

f64 = np.float64


def eight_schools():
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    s = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    with pm.Model() as m:
        mu = pm.Normal("mu", f64(0), f64(5))
        tau = pm.HalfNormal("tau", f64(5))
        z = pm.Normal("z", f64(0), f64(1), shape=8)
        pm.Normal("y", mu + tau * z, s, observed=y)
    return m


def poisson_glm(N=10_000, K=5, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(N, K))
    beta = r.normal(scale=0.5, size=K)
    y = r.poisson(np.exp(1.0 + X @ beta))
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        pm.Poisson("y", mu=pm.math.exp(a + X @ b), observed=y)
    return m


def hier_regression(N=10_000, G=20, K=5, seed=0):
    r = np.random.default_rng(seed)
    g = np.sort(r.integers(0, G, size=N))
    X = r.normal(size=(N, K))
    y = (1.0 + 0.7 * r.normal(size=G))[g] + X @ r.normal(size=K) + 0.8 * r.normal(size=N)
    with pm.Model() as m:
        mu_a = pm.Normal("mu_a", f64(0), f64(5))
        sigma_a = pm.HalfNormal("sigma_a", f64(2.5))
        a = pm.Normal("a", mu_a, sigma_a, shape=G)
        beta = pm.Normal("beta", f64(0), f64(2), shape=K)
        sigma = pm.HalfNormal("sigma", f64(1))
        pm.Normal("y", a[g] + X @ beta, sigma, observed=y)
    return m


def mmm_data(G=50, T=156, C=6, L=12, seed=0):
    """Simulated weekly spend and sales. Returns lagged spend ``xl`` (G, T, L, C), with
    ``xl[g, t, l, c]`` the spend of channel c in region g at week t - l (0 before week 0),
    seasonality regressors ``F`` (T, 4), a scaled trend ``t`` (T,) and sales ``y`` (G, T)."""
    r = np.random.default_rng(seed)
    x = r.gamma(2.0, 0.5, size=(G, T, C)) * (r.random(size=(G, T, C)) < 0.8)
    xl = np.zeros((G, T, L, C))
    for lag in range(L):
        xl[:, lag:, lag, :] = x[:, : T - lag, :]
    week = np.arange(T)
    F = np.column_stack([f(2 * np.pi * k * week / 52.0) for k in (1, 2) for f in (np.sin, np.cos)])
    trend = week / T - 0.5
    alpha = r.uniform(0.2, 0.7, size=C)
    lam = r.uniform(0.6, 1.6, size=C)
    beta = 0.5 * np.exp(0.3 * r.normal(size=(G, C)))
    w = alpha[None, :] ** np.arange(L)[:, None]
    w = w / w.sum(axis=0)
    ad = (xl * w).sum(axis=2)
    mu = (1.0 + 0.3 * r.normal(size=G))[:, None] + 0.4 * trend + F @ r.normal(scale=0.2, size=4) \
        + (beta[:, None, :] * np.tanh(0.5 * lam * ad)).sum(axis=2)
    y = mu + 0.3 * r.normal(size=(G, T))
    return {"xl": xl, "F": F, "trend": trend, "y": y}


def geo_mmm(G=50, T=156, C=6, L=12, seed=0):
    """Region-level media mix model. Per channel: adstock decay ``alpha`` and saturation rate
    ``lam`` shared by all regions; channel effect ``beta`` varies by region around a national
    mean. Saturation is the logistic curve (1 - exp(-lam x)) / (1 + exp(-lam x)), written as
    tanh(lam x / 2)."""
    d = mmm_data(G, T, C, L, seed)
    lags = np.arange(L, dtype=f64)[:, None]
    with pm.Model() as m:
        alpha = pm.Beta("alpha", f64(2), f64(2), shape=C)
        lam = pm.Gamma("lam", f64(3), f64(3), shape=C)
        beta_mu = pm.Normal("beta_mu", f64(-1), f64(1), shape=C)
        beta_sd = pm.HalfNormal("beta_sd", f64(0.5), shape=C)
        beta_z = pm.Normal("beta_z", f64(0), f64(1), shape=(G, C))
        a_mu = pm.Normal("a_mu", f64(0), f64(2))
        a_sd = pm.HalfNormal("a_sd", f64(1))
        a_z = pm.Normal("a_z", f64(0), f64(1), shape=G)
        slope = pm.Normal("slope", f64(0), f64(1))
        gamma = pm.Normal("gamma", f64(0), f64(1), shape=4)
        sigma = pm.HalfNormal("sigma", f64(1))
        w = pt.exp(lags * pt.log(alpha)[None, :])
        w = w / w.sum(axis=0)
        ad = (d["xl"] * w[None, None, :, :]).sum(axis=2)
        beta = pt.exp(beta_mu + beta_sd * beta_z)
        media = (beta[:, None, :] * pt.tanh(0.5 * lam * ad)).sum(axis=2)
        base = (a_mu + a_sd * a_z)[:, None] + slope * d["trend"][None, :] + pt.dot(d["F"], gamma)[None, :]
        pm.Normal("y", base + media, sigma, observed=d["y"])
    return m


# name -> (builder, sizes); sizes maps a size label to keyword arguments.
MODELS = {
    "eight_schools": (eight_schools, {"tiny": {}, "small": {}}),
    "poisson_glm": (poisson_glm, {"tiny": {"N": 200, "K": 3}, "small": {"N": 10_000, "K": 5},
                                  "large": {"N": 1_000_000, "K": 10}}),
    "hier_regression": (hier_regression, {"tiny": {"N": 300, "G": 4, "K": 2}, "small": {"N": 10_000, "G": 20, "K": 5},
                                          "large": {"N": 1_000_000, "G": 200, "K": 10}}),
    "geo_mmm": (geo_mmm, {"tiny": {"G": 3, "T": 30, "C": 2, "L": 4}, "small": {"G": 5, "T": 104, "C": 4, "L": 8},
                          "large": {"G": 50, "T": 156, "C": 6, "L": 12}}),
}


def build(name, size):
    builder, sizes = MODELS[name]
    return builder(**sizes[size])
