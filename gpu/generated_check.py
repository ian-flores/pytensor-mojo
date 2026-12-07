"""GPU kernels generated from PyMC models (pytensor_mojo.gpucodegen), checked and timed against
the generated CPU kernel for the same model.

Models: ``poisson`` (regression, 5 predictors), ``groups`` (normal regression with a varying
intercept per group), ``groups_poisson`` (the same with a Poisson likelihood) and ``crossed``
(two crossed group effects). For each model and data size N: the largest error against the CPU
kernel over a few points, and the time per logp-and-gradient evaluation on the GPU (launch,
copies and host reduction included) and on one CPU thread. With ``--sample`` it instead runs NUTS
with the evaluations on the GPU and on one CPU thread per chain, and compares the two posteriors
(difference of means in Monte Carlo standard errors, effective sample size, R-hat).

Usage: python gpu/generated_check.py [--float64] [--sample --chains 4 --tune 1000 --draws 10000]
       [--models a,b] [N ...]
"""
import pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
f64 = np.float64


def poisson(n, seed=0, K=5):
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(n, K))
    y = r.poisson(np.exp(1.0 + X @ r.normal(scale=0.5, size=K)))
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        pm.Poisson("y", mu=pm.math.exp(a + X @ b), observed=y)
    return m


def groups(n, seed=0, K=3, G=50, likelihood="normal", crossed=0, centered=True):
    """Regression with a varying intercept per group; ``crossed`` adds a second, crossed group
    effect with that many levels. Centered by default: with many rows per group the data pin
    each intercept down, and the non-centered form then mixes very slowly under NUTS."""
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(n, K))
    idx = r.integers(0, G, size=n)
    eta = 0.5 + r.normal(scale=0.5, size=G)[idx] + X @ r.normal(scale=0.3, size=K)
    if crossed:
        idx2 = r.integers(0, crossed, size=n)
        eta = eta + r.normal(scale=0.3, size=crossed)[idx2]
    with pm.Model() as m:
        mu_a = pm.Normal("mu_a", f64(0), f64(1))
        sd_a = pm.HalfNormal("sd_a", f64(1))
        if centered:
            a = pm.Normal("a", mu_a, sd_a, shape=G)
        else:
            a = mu_a + sd_a * pm.Normal("z", f64(0), f64(1), shape=G)
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        e = a[idx] + pm.math.dot(X, b)
        if crossed:
            sd_c = pm.HalfNormal("sd_c", f64(1))
            if centered:
                c = pm.ZeroSumNormal("c", sd_c, shape=crossed)
            else:
                c = sd_c * pm.Normal("zc", f64(0), f64(1), shape=crossed)
            e = e + c[idx2]
        if likelihood == "normal":
            s = pm.HalfNormal("s", f64(1))
            pm.Normal("y", e, s, observed=eta + r.normal(scale=0.7, size=n))
        else:
            pm.Poisson("y", pm.math.exp(e), observed=r.poisson(np.exp(eta)))
    return m


def logistic(n, seed=0, K=4):
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.5, size=(n, K))
    y = r.random(n) < 1 / (1 + np.exp(-(0.3 + X @ r.normal(scale=0.7, size=K))))
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        pm.Bernoulli("y", logit_p=a + X @ b, observed=y.astype(np.int64))
    return m


def gamma_glm(n, seed=0, K=3, G=0):
    """Gamma regression with a log link; ``G`` adds a varying intercept with that many groups."""
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(n, K))
    idx = r.integers(0, max(G, 1), size=n)
    mu = np.exp(0.5 + X @ r.normal(scale=0.4, size=K) + (r.normal(scale=0.3, size=max(G, 1))[idx] if G else 0.0))
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2), shape=G)[idx] if G else pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        shape = pm.Exponential("shape", f64(1))
        pm.Gamma("y", alpha=shape, beta=shape / pm.math.exp(a + X @ b), observed=r.gamma(3.0, mu / 3.0))
    return m


def beta_binomial(n, seed=0):
    """One Beta-distributed probability per row: the parameter vector is as long as the data."""
    import pymc as pm
    r = np.random.default_rng(seed)
    trials = r.integers(5, 60, size=n)
    y = r.binomial(trials, r.beta(2.0, 5.0, size=n))
    with pm.Model() as m:
        mu = pm.Beta("mu", f64(2), f64(2))
        kappa = pm.Gamma("kappa", f64(2), f64(0.05))
        theta = pm.Beta("theta", alpha=mu * kappa, beta=(1 - mu) * kappa, shape=n)
        pm.Binomial("y", n=trials, p=theta, observed=y)
    return m


def row_effects(n, seed=0):
    """Poisson counts with one random effect per row."""
    import pymc as pm
    r = np.random.default_rng(seed)
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        s = pm.HalfNormal("s", f64(1))
        z = pm.Normal("z", f64(0), f64(1), shape=n)
        pm.Poisson("y", pm.math.exp(a + s * z), observed=r.poisson(np.exp(0.5 + 0.4 * r.normal(size=n))))
    return m


def lookup_2d(n, seed=0, G=30, H=8):
    """A cell mean looked up with two indices, ``A[i, j]``."""
    import pymc as pm
    r = np.random.default_rng(seed)
    i, j = r.integers(0, G, size=n), r.integers(0, H, size=n)
    truth = r.normal(size=(G, H))
    with pm.Model() as m:
        A = pm.Normal("A", f64(0), f64(1), shape=(G, H))
        s = pm.HalfNormal("s", f64(1))
        pm.Normal("y", A[i, j], s, observed=truth[i, j] + r.normal(scale=0.5, size=n))
    return m


def slopes(n, seed=0, G=30):
    """Varying intercept and varying slope per group."""
    import pymc as pm
    r = np.random.default_rng(seed)
    x = r.normal(size=n)
    idx = r.integers(0, G, size=n)
    y = r.normal(size=G)[idx] + r.normal(scale=0.5, size=G)[idx] * x + r.normal(scale=0.6, size=n)
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(1), shape=G)
        b = pm.Normal("b", f64(0), f64(1), shape=G)
        s = pm.HalfNormal("s", f64(1))
        pm.Normal("y", a[idx] + b[idx] * x, s, observed=y)
    return m


def logistic_groups(n, seed=0, K=3, G=40):
    """Logistic regression with a varying intercept: a group lookup next to stored arrays."""
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.5, size=(n, K))
    idx = r.integers(0, G, size=n)
    eta = r.normal(scale=0.8, size=G)[idx] + X @ r.normal(scale=0.7, size=K)
    with pm.Model() as m:
        sd = pm.HalfNormal("sd", f64(1))
        a = pm.Normal("a", f64(0), sd, shape=G)
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        pm.Bernoulli("y", logit_p=a[idx] + X @ b, observed=(r.random(n) < 1 / (1 + np.exp(-eta))).astype(np.int64))
    return m


def row_effects_groups(n, seed=0, G=40):
    """One random effect per row on top of a group intercept: per-row parameters in sorted rows."""
    import pymc as pm
    r = np.random.default_rng(seed)
    idx = r.integers(0, G, size=n)
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(1), shape=G)
        s = pm.HalfNormal("s", f64(1))
        z = pm.Normal("z", f64(0), f64(1), shape=n)
        pm.Poisson("y", pm.math.exp(a[idx] + s * z), observed=r.poisson(np.exp(0.5 + 0.4 * r.normal(size=n))))
    return m


def negative_binomial(n, seed=0, K=3):
    """Overdispersed counts: lgamma and digamma of a free parameter in every row."""
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(n, K))
    mu = np.exp(1.0 + X @ r.normal(scale=0.4, size=K))
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        alpha = pm.Exponential("alpha", f64(0.5))
        pm.NegativeBinomial("y", mu=pm.math.exp(a + X @ b), alpha=alpha, observed=r.negative_binomial(3.0, 3.0 / (3.0 + mu)))
    return m


def probit(n, seed=0, K=3):
    import pymc as pm
    from scipy.stats import norm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.5, size=(n, K))
    y = r.random(n) < norm.cdf(0.2 + X @ r.normal(scale=0.7, size=K))
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(2))
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        pm.Bernoulli("y", p=pm.math.invprobit(a + X @ b), observed=y.astype(np.int64))
    return m


def weibull(n, seed=0, K=3):
    """Survival times: a power with a free exponent in every row."""
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.3, size=(n, K))
    scale = np.exp(0.5 + X @ r.normal(scale=0.3, size=K))
    with pm.Model() as m:
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        k = pm.Gamma("k", f64(2), f64(1))
        pm.Weibull("y", alpha=k, beta=pm.math.exp(X @ b), observed=scale * r.weibull(1.5, size=n) + 1e-3)
    return m


def ordered_logistic(n, seed=0, K=3):
    import pymc as pm
    r = np.random.default_rng(seed)
    X = r.normal(scale=0.5, size=(n, K))
    eta = X @ r.normal(scale=0.8, size=K) + r.logistic(size=n)
    with pm.Model() as m:
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        c = pm.Normal("c", f64(0), f64(2), shape=3, transform=pm.distributions.transforms.ordered,
                      initval=np.array([-1.0, 0.0, 1.0]))
        pm.OrderedLogistic("y", eta=X @ b, cutpoints=c, observed=np.digitize(eta, [-1.0, 0.0, 1.0]))
    return m


def mixture(n, seed=0):
    import pymc as pm
    r = np.random.default_rng(seed)
    y = np.where(r.random(n) < 0.3, r.normal(-2.0, 1.0, n), r.normal(1.5, 1.0, n))
    with pm.Model() as m:
        w = pm.Dirichlet("w", np.ones(2))
        mu = pm.Normal("mu", f64(0), f64(3), shape=2, initval=np.array([-1.0, 1.0]))
        pm.NormalMixture("y", w=w, mu=mu, sigma=f64(1), observed=y)
    return m


MODELS = {
    "logistic": logistic,
    "gamma_glm": gamma_glm,
    "gamma_glm_groups": lambda n, seed=0: gamma_glm(n, seed, G=40),
    "beta_binomial": beta_binomial,
    "row_effects": row_effects,
    "lookup_2d": lookup_2d,
    "slopes": slopes,
    "mixture": mixture,
    "negative_binomial": negative_binomial,
    "probit": probit,
    "weibull": weibull,
    "ordered_logistic": ordered_logistic,
    "logistic_groups": logistic_groups,
    "row_effects_groups": row_effects_groups,
    "poisson": poisson,
    "groups": groups,
    "groups_poisson": lambda n, seed=0: groups(n, seed, likelihood="poisson"),
    "crossed": lambda n, seed=0: groups(n, seed, crossed=20),
    "groups_noncentered": lambda n, seed=0: groups(n, seed, centered=False),
}


def _time(f, q, min_s=0.3):
    f(q)
    reps, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_s:
        f(q); reps += 1
    return (time.perf_counter() - t0) / reps


def compile_both(which, n, dtype):
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import compile_model_capi
    m = MODELS[which](n)
    tag = f"{which}_{n}"
    so, data, dim, info = gc.compile_model_gpu(m, f"gg_{tag}_{dtype}", dtype)
    cso, cdata = compile_model_capi(m, f"gc_{tag}")[:2]
    return dict(model=m, dim=dim, info=info, gpu=(so, f"gg_{tag}_{dtype}", data), cpu=(cso, f"gc_{tag}", cdata))


def run(which, n, dtype="float32"):
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel
    b = compile_both(which, n, dtype)
    dim = b["dim"]
    g, c = gc.GpuModel(*b["gpu"], dim), CapiModel(*b["cpu"])
    try:
        lp_err = g_err = 0.0
        for seed in range(5):
            q = np.random.default_rng(seed).normal(scale=0.3, size=dim)
            rc1, l1, g1 = c(q)
            rc2, l2, g2 = g(q)
            assert rc1 == rc2 == 0, (rc1, rc2)
            lp_err = max(lp_err, abs(l2 - l1) / abs(l1))
            g_err = max(g_err, np.max(np.abs(g2 - g1)) / np.max(np.abs(g1)))
        k = b["info"]["gpu_kernels"]
        return dict(model=which, n=n, dtype=dtype, lp_err=lp_err, grad_err=g_err,
                    gpu_us=_time(g, q) * 1e6, cpu_us=_time(c, q) * 1e6,
                    gpu_threads=[x["n_threads"] for x in k], values_per_row=[len(x["slots"]) for x in k])
    finally:
        g.close()


def sample(which, n, dtype="float32", chains=4, tune=500, draws=500, seed=1):
    from nuts_bench.runners import run_mojo
    b = compile_both(which, n, dtype)
    dim = b["dim"]
    g = run_mojo(*b["gpu"][:2], chains=chains, tune=tune, draws=draws, seed=seed, data=b["gpu"][2])
    c = run_mojo(*b["cpu"][:2], chains=chains, tune=tune, draws=draws, seed=seed, data=b["cpu"][2])
    import arviz as az
    G, C = g["draws"], c["draws"]                       # (chains, draws, dim)
    mg, mc = G.reshape(-1, dim).mean(0), C.reshape(-1, dim).mean(0)
    se = np.sqrt(np.asarray(az.mcse(G)) ** 2 + np.asarray(az.mcse(C)) ** 2)
    return dict(model=which, n=n, dtype=dtype, chains=chains, tune=tune, draws=draws,
                gpu_seconds=round(g["sample_seconds"], 3), cpu_seconds=round(c["sample_seconds"], 3),
                # the two runs are independent estimates: their means should differ by a few
                # Monte Carlo standard errors at most
                max_mean_diff_in_mcse=round(float(np.max(np.abs(mg - mc) / se)), 2),
                max_mean_diff_in_sd=round(float(np.max(np.abs(mg - mc) / C.reshape(-1, dim).std(0))), 4),
                max_sd_ratio_off=round(float(np.max(np.abs(G.reshape(-1, dim).std(0) / C.reshape(-1, dim).std(0) - 1))), 4),
                gpu_min_ess=round(float(np.min(az.ess(G)))), cpu_min_ess=round(float(np.min(az.ess(C)))),
                gpu_max_rhat=round(float(np.max(az.rhat(G))), 4), cpu_max_rhat=round(float(np.max(az.rhat(C))), 4),
                gpu_divergences=g["divergences"], cpu_divergences=c["divergences"],
                gpu_steps=g["n_steps_total"], cpu_steps=c["n_steps_total"])


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("n", nargs="*", type=lambda a: int(float(a)), default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    dtype = "float64" if a.float64 else "float32"
    for w in a.models.split(","):
        for n in a.n:
            if a.sample:
                print(json.dumps(sample(w, n, dtype, a.chains, a.tune, a.draws, a.seed)), flush=True)
                continue
            r = run(w, n, dtype)
            print(f"{w:<15} N={n:>10,} {dtype}  GPU {r['gpu_us']:9.1f} us  CPU {r['cpu_us']:9.1f} us  "
                  f"speedup {r['cpu_us'] / r['gpu_us']:5.2f}x  logp err {r['lp_err']:.1e}  grad err {r['grad_err']:.1e}  "
                  f"threads {r['gpu_threads']}  values/row {r['values_per_row']}", flush=True)
