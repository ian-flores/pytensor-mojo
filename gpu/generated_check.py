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

Issue #56 checks, on the five models of the benchmark page (``FIVE``: hierarchical linear
regression, Poisson GLM, robust Student-t regression, Beta-Binomial, eight schools), each
writing one JSON record per line to ``--out`` as soon as it is measured (a record already in
that file is not measured again, so an interrupted run resumes):

  --match    posterior of ``sample(model, device="gpu")`` against ``sample(model)`` (CPU),
             per coordinate z = difference of means / combined MCSE, against a Bonferroni limit;
             models with no loop long enough for the large-data path (eight schools) are
             sampled with ``gpu_chains.sample_chains`` instead, and the record says so
  --sweep    time of one logp-and-gradient evaluation on the GPU, on one CPU thread and per
             evaluation with four CPU threads busy, over row counts N; the crossover is
             where the GPU becomes faster and stays faster
  --compare  sampling time at N rows: GPU, pytensor-mojo on the CPU, and nutpie on the same
             machine, nutpie once with one BLAS thread and once at the BLAS default

  python gpu/generated_check.py --match [--float64] [--tune 1000 --draws 10000] --out match.jsonl
  python gpu/generated_check.py --sweep [--float64] [N ...] --out sweep.jsonl
  python gpu/generated_check.py --compare --dtypes float32,float64 --tune 1000 --draws 10000 1e6 --out compare.jsonl
"""
import json
import os
import pathlib
import platform
import subprocess
import sys
import threading
import time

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


def centered_groups(n, seed=13, G=40):
    """Center by a global mean so the sorted lookup and unsorted likelihood
    must run in separate loops even when PyTensor fuses the Gamma GLM."""
    import pymc as pm
    r = np.random.default_rng(seed)
    idx = r.integers(0, G, size=n)
    x = r.normal(size=n)
    with pm.Model() as m:
        a = pm.Normal("a", f64(0), f64(1), shape=G)
        b = pm.Normal("b", f64(0), f64(1))
        rate = pm.math.exp(a[idx] + b * x)
        pm.Normal("y", rate - rate.mean(), f64(1), observed=r.normal(size=n))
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


def hlr(n, seed=0):
    """Hierarchical linear regression of the benchmark page (20 groups, 5 predictors), n rows."""
    from pytensor_mojo import hlr_ref
    return hlr_ref.build_model(hlr_ref.make_data(N=n, seed=seed))


def robust_studentt(n, seed=0):
    """Robust Student-t regression of the benchmark page (3 predictors, nu free), n rows."""
    sys.path[:0] = [p for p in (str(ROOT / "bench"),) if p not in sys.path]
    from phase4_sampling import robust_regression
    return robust_regression(N=n, seed=seed)


def eight_schools(n=8, seed=0):
    """Eight schools, non-centered: always 8 rows, whatever ``n`` is."""
    from pytensor_mojo import eight_schools_ref
    return eight_schools_ref.build_model()


MODELS = {
    "hlr": hlr,
    "robust_studentt": robust_studentt,
    "eight_schools": eight_schools,
    "logistic": logistic,
    "gamma_glm": gamma_glm,
    "centered_groups": centered_groups,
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


def compile_both(which, n, dtype, target="gpu"):
    """The GPU library (``target="cpu"``: its CPU-target build, for testing) and the CPU kernel."""
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import compile_model_capi
    m = MODELS[which](n)
    tag = f"{which}_{n}"
    name = f"gg_{tag}_{dtype}" + ("_cpu" if target == "cpu" else "")
    so, data, dim, info = gc.compile_model_gpu(m, name, dtype, target=target)
    cso, cdata = compile_model_capi(m, f"gc_{tag}")[:2]
    return {"model": m, "dim": dim, "info": info, "gpu": (so, name, data), "cpu": (cso, f"gc_{tag}", cdata)}


def run(which, n, dtype="float32", target="gpu"):
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel
    b = compile_both(which, n, dtype, target)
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
        return {"model": which, "n": n, "dtype": dtype, "lp_err": lp_err, "grad_err": g_err,
                    "gpu_us": _time(g, q) * 1e6, "cpu_us": _time(c, q) * 1e6,
                    "gpu_threads": [x["n_threads"] for x in k], "values_per_row": [len(x["slots"]) for x in k]}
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
    return {"model": which, "n": n, "dtype": dtype, "chains": chains, "tune": tune, "draws": draws,
                "gpu_seconds": round(g["sample_seconds"], 3), "cpu_seconds": round(c["sample_seconds"], 3),
                # the two runs are independent estimates: their means should differ by a few
                # Monte Carlo standard errors at most
                "max_mean_diff_in_mcse": round(float(np.max(np.abs(mg - mc) / se)), 2),
                "max_mean_diff_in_sd": round(float(np.max(np.abs(mg - mc) / C.reshape(-1, dim).std(0))), 4),
                "max_sd_ratio_off": round(float(np.max(np.abs(G.reshape(-1, dim).std(0) / C.reshape(-1, dim).std(0) - 1))), 4),
                "gpu_min_ess": round(float(np.min(az.ess(G)))), "cpu_min_ess": round(float(np.min(az.ess(C)))),
                "gpu_max_rhat": round(float(np.max(az.rhat(G))), 4), "cpu_max_rhat": round(float(np.max(az.rhat(C))), 4),
                "gpu_divergences": g["divergences"], "cpu_divergences": c["divergences"],
                "gpu_steps": g["n_steps_total"], "cpu_steps": c["n_steps_total"]}


# ------------------------------------------------------------------ issue #56: the five models
# The five models of "Five models, measured carefully" on the benchmark page, with the same
# priors and data generators as bench/phase2_nuts.py and bench/phase4_sampling.py (``poisson``
# and ``beta_binomial`` above are phase4's ``poisson_glm`` and ``beta_binomial``). The size is
# rows, or groups for the Beta-Binomial, which has one parameter per group.
# key -> (MODELS key, size on the benchmark page, size used by --match)
FIVE = {
    "hlr": ("hlr", 10_000, 10_000),
    "poisson_glm": ("poisson", 10_000, 10_000),
    "robust_studentt": ("robust_studentt", 5_000, 5_000),
    # 200 groups on the benchmark page: too few for a GPU loop (MIN_ROWS = 2,048)
    "beta_binomial": ("beta_binomial", 200, 4_096),
    # 8 rows: no loop long enough for the large-data path; --match uses the many-chain path
    "eight_schools": ("eight_schools", 8, 8),
}
LARGE_DATA = ["hlr", "poisson_glm", "robust_studentt", "beta_binomial"]
SWEEP_N = [10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000, 2_000_000, 3_000_000]
BLAS_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def is_apple():
    return sys.platform == "darwin"


def machine(note=""):
    """Where and when a record was measured. ``load_1min`` shows whether the machine was busy."""
    from nuts_bench.runners import cpu_name
    gpu = None
    if is_apple():
        gpu = f"{cpu_name()} GPU (Metal)"
    else:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                               check=False, capture_output=True, text=True, timeout=30)
            gpu = r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
        except (OSError, subprocess.TimeoutExpired):
            pass
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, cwd=ROOT, capture_output=True, text=True)
    return {"cpu": cpu_name(), "cpus": os.cpu_count(), "gpu": gpu, "os": platform.platform(),
                "load_1min": round(os.getloadavg()[0], 2), "git": git.stdout.strip() or None,
                "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note}


class Records:
    """JSON lines in ``path``, one per measurement, flushed as written. A record whose ``key``
    is already in the file is skipped, so rerunning an interrupted command resumes it."""

    def __init__(self, path, note=""):
        self.path, self.note = (pathlib.Path(path) if path else None), note
        self.done = set()
        if self.path and self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.done.add(json.loads(line).get("key"))

    def has(self, key):
        return key in self.done

    def write(self, rec):
        rec = dict(rec, machine=machine(self.note))
        print(json.dumps({k: v for k, v in rec.items() if k not in ("summary", "machine")}), flush=True)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                os.fsync(f.fileno())
        self.done.add(rec["key"])


def _summ_tree(tree):
    from nuts_bench.runners import summarize
    return summarize({k: np.asarray(v.values) for k, v in tree["posterior"].data_vars.items()})


def _diag(s):
    """Smallest bulk ESS, largest R-hat and largest MCSE / sd over the coordinates of a summary."""
    return {"min_ess_bulk": round(min(r["ess_bulk"] for r in s.values()), 1),
                "max_rhat": round(max(r["rhat"] for r in s.values()), 5),
                "max_mcse_sd": round(max(r["mcse"] / r["sd"] for r in s.values() if r["sd"] > 0), 5)}


def _sample_kw(chains, tune, draws, seed):
    return {"chains": chains, "cores": chains, "tune": tune, "draws": draws, "random_seed": seed, "progressbar": False,
                "quiet": True, "compute_convergence_checks": False}


def match(key, n=None, dtype="float32", chains=4, tune=1000, draws=1000, seed=1,
          many_chains=1024, many_tune=300, many_draws=200, alpha=None, sd_rtol=0.2):
    """Posterior of the GPU path against the CPU path of pytensor-mojo for one of ``FIVE``.

    Large-data path: ``sample(model, device="gpu")``. If the generator refuses the model
    (``NotImplementedError``: no loop long enough), the many-chain path
    ``gpu_chains.sample_chains`` instead. The CPU run is ``sample(model)`` with the same settings.
    Per coordinate of the posterior, z = (mean_gpu - mean_cpu) / hypot(mcse_gpu, mcse_cpu),
    which is close to N(0, 1) when both sample the same posterior. ``passed``: every |z| is
    under the Bonferroni limit for the number of coordinates (``nuts_bench.runners.mean_z_limit``,
    family-wise false-alarm rate ``alpha``) and every sd is within ``sd_rtol`` of the CPU's.
    """
    from pytensor_mojo.sample import sample
    mk, _, n0 = FIVE[key]
    n = n or n0
    m = MODELS[mk](n)
    refused = None
    t0 = time.perf_counter()
    try:
        g = sample(m, device="gpu", gpu_dtype=dtype, **_sample_kw(chains, tune, draws, seed))
        path, gdiv = "large-data", int(np.asarray(g["sample_stats"]["diverging"].values).sum())
        gpu_run = {"chains": chains, "tune": tune, "draws": draws, "sampling_s": round(float(g.attrs["sampling_time"]), 3)}
    except NotImplementedError as e:
        from pytensor_mojo import gpu_chains
        refused = str(e)
        g, info = gpu_chains.sample_chains(m, chains=many_chains, tune=many_tune, draws=many_draws, seed=seed,
                                           dtype=dtype, return_inferencedata=True)
        path, gdiv = "many-chain", info.get("n_divergent")
        gpu_run = {"chains": many_chains, "tune": many_tune, "draws": many_draws,
                       "sampling_s": round(info["sampling_seconds"], 3), "warmup_s": round(info["warmup_seconds"], 3),
                       "n_leapfrog": info["n_leapfrog"]}
    gpu_run["wall_s"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    c = sample(m, **_sample_kw(chains, tune, draws, seed))
    cpu_run = {"chains": chains, "tune": tune, "draws": draws, "sampling_s": round(float(c.attrs["sampling_time"]), 3),
                   "wall_s": round(time.perf_counter() - t0, 1)}
    sg, sc = _summ_tree(g), _summ_tree(c)
    gpu_run.update(_diag(sg), divergences=gdiv)
    cpu_run.update(_diag(sc), divergences=int(np.asarray(c["sample_stats"]["diverging"].values).sum()))
    return dict(kind="match", key=f"match|{key}|{n}|{dtype}", model=key, n=n, dtype=dtype, path=path,
                refused=refused, **match_summaries(sg, sc, alpha, sd_rtol), gpu=gpu_run, cpu=cpu_run)


def match_summaries(sg, sc, alpha=None, sd_rtol=0.2):
    """The checks of ``match`` from two posterior summaries (coordinate -> mean, sd, mcse):
    per coordinate z = (mean_gpu - mean_cpu) / hypot(mcse_gpu, mcse_cpu) against the Bonferroni
    limit, the mean difference in CPU sds, and the relative sd difference."""
    from nuts_bench.runners import MEAN_ALPHA, mean_z_limit
    alpha = alpha or MEAN_ALPHA
    lim = mean_z_limit(len(sc), alpha)
    z = {k: (sg[k]["mean"] - sc[k]["mean"]) / np.hypot(sg[k]["mcse"], sc[k]["mcse"]) for k in sc}
    dsd = {k: abs(sg[k]["mean"] - sc[k]["mean"]) / sc[k]["sd"] for k in sc}
    sdr = {k: abs(sg[k]["sd"] / sc[k]["sd"] - 1) for k in sc}
    worst = max(z, key=lambda k: abs(z[k]))
    bad = [k for k in sc if not (abs(z[k]) < lim and sdr[k] < sd_rtol)]
    return {"coords": len(sc), "z_limit": round(lim, 3), "alpha": alpha, "max_abs_z": round(abs(z[worst]), 3),
                "worst_coord": worst, "max_mean_diff_sd": round(max(dsd.values()), 4),
                "max_sd_rel_diff": round(max(sdr.values()), 4), "passed": not bad, "failing": bad[:10]}


def match_from_compare(g, c):
    """A ``match`` record from two ``--compare`` records of one model and size (``g`` the GPU
    run, ``c`` the CPU run) that carry posterior summaries; None if either has none."""
    if not (g.get("summary") and c.get("summary")):
        return None
    run = lambda r: {k: r[k] for k in ("chains", "tune", "draws", "sampling_s", "min_ess_bulk",  # noqa: E731
                                       "max_rhat", "max_mcse_sd", "divergences")}
    return dict(kind="match", key=f"match|{g['model']}|{g['n']}|{g['dtype']}|compare", model=g["model"], n=g["n"],
                dtype=g["dtype"], path="large-data", refused=None, source="compare",
                **match_summaries(g["summary"], c["summary"]), gpu=run(g), cpu=run(c))


def _per_call(f, x, min_s):
    """Seconds per call of ``f(x)``, from as many calls as fit in ``min_s`` (one warm-up call)."""
    f(x)
    reps, t0 = 0, time.perf_counter()
    while True:
        f(x)
        reps += 1
        dt = time.perf_counter() - t0
        if dt >= min_s:
            return dt / reps


def _per_call_threads(fs, x, k):
    """Wall seconds per evaluation with ``len(fs)`` threads each making ``k`` calls at once
    (ctypes releases the GIL during the call): the throughput four NUTS chains get from four
    CPU threads."""
    start = threading.Barrier(len(fs) + 1)

    def work(f):
        start.wait()
        for _ in range(k):
            f(x)
    ts = [threading.Thread(target=work, args=(f,)) for f in fs]
    for t in ts:
        t.start()
    start.wait()
    t0 = time.perf_counter()
    for t in ts:
        t.join()
    return (time.perf_counter() - t0) / (k * len(fs))


def sweep_point(key, n, dtype="float32", threads=(1, 4), repeats=5, min_s=0.2):
    """One row count of the crossover sweep: compile the GPU and CPU kernels for ``n`` rows,
    check them against each other, then time one evaluation ``repeats`` times, interleaved."""
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel
    mk = FIVE[key][0]
    rec = {"kind": "sweep", "key": f"sweep|{key}|{n}|{dtype}", "model": key, "n": n, "dtype": dtype, "repeats": repeats}
    t0 = time.perf_counter()
    try:
        b = compile_both(mk, n, dtype)
    except NotImplementedError as e:
        return dict(rec, refused=str(e))
    rec["compile_s"] = round(time.perf_counter() - t0, 1)
    dim = b["dim"]
    g = gc.GpuModel(*b["gpu"], dim)
    cs = [CapiModel(*b["cpu"]) for _ in range(max(threads))]
    try:
        lp_err = g_err = 0.0
        for s in range(3):
            q = np.random.default_rng(s).normal(scale=0.3, size=dim)
            rc1, l1, g1 = cs[0](q)
            rc2, l2, g2 = g(q)
            assert rc1 == rc2 == 0, (rc1, rc2)
            lp_err = max(lp_err, abs(l2 - l1) / abs(l1))
            g_err = max(g_err, float(np.max(np.abs(g2 - g1)) / np.max(np.abs(g1))))
        times = {"gpu": []} | {f"cpu{t}": [] for t in threads}
        for _ in range(repeats):
            times["gpu"].append(_per_call(g, q, min_s))
            for t in threads:
                if t == 1:
                    times["cpu1"].append(_per_call(cs[0], q, min_s))
                else:
                    k = max(2, int(min_s / max(times.get("cpu1", [None])[-1] or _per_call(cs[0], q, 0.05), 1e-7)))
                    times[f"cpu{t}"].append(_per_call_threads(cs[:t], q, k))
        for name, v in times.items():
            rec[f"{name}_us_min"] = round(min(v) * 1e6, 2)
            rec[f"{name}_us_median"] = round(float(np.median(v)) * 1e6, 2)
        rec.update(dim=dim, lp_err=lp_err, grad_err=g_err,
                   gpu_kernels=len(b["info"]["gpu_kernels"]), kept_on_cpu=b["info"].get("kept_on_cpu"))
        return rec
    finally:
        g.close()


def crossover(rows, cpu="cpu1", stat="min"):
    """Row count where the GPU becomes faster than ``cpu`` and stays faster, from sweep records
    of one model and dtype. Interpolated linearly in log(rows) on log(CPU time / GPU time)
    between the last N where the GPU is slower and the next. Returns a dict: ``n`` (rounded to
    two significant figures), ``between`` (the two measured N), or ``below`` / ``above`` when
    the GPU wins at every N measured or at none."""
    rows = sorted((r for r in rows if f"gpu_us_{stat}" in r and f"{cpu}_us_{stat}" in r), key=lambda r: r["n"])
    if not rows:
        return None
    lr = [np.log(r[f"{cpu}_us_{stat}"] / r[f"gpu_us_{stat}"]) for r in rows]
    losing = [i for i, v in enumerate(lr) if v <= 0]
    if not losing:
        return {"below": rows[0]["n"]}
    i = losing[-1]
    if i == len(rows) - 1:
        return {"above": rows[-1]["n"]}
    a, b = np.log(rows[i]["n"]), np.log(rows[i + 1]["n"])
    x = float(np.exp(a + (0 - lr[i]) * (b - a) / (lr[i + 1] - lr[i])))
    return {"n": int(float(f"{x:.2g}")), "between": [rows[i]["n"], rows[i + 1]["n"]]}


def _blas_env(setting):
    env = dict(os.environ)
    for k in BLAS_VARS:
        env.pop(k, None)
        if setting == "1":
            env[k] = "1"
    return env


def nutpie_run(key, n, chains, tune, draws, seed):
    """nutpie (numba backend) on one of ``FIVE``: the same model and data as the GPU run. Run in
    a child process so the BLAS thread setting takes effect before numpy loads its BLAS."""
    import nutpie

    from nuts_bench.runners import summarize
    m = MODELS[FIVE[key][0]](n)
    t0 = time.perf_counter()
    cm = nutpie.compile_pymc_model(m, backend="numba")
    compile_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    tr = nutpie.sample(cm, chains=chains, tune=tune, draws=draws, seed=seed, cores=chains, progress_bar=False)
    sampling_s = time.perf_counter() - t0
    s = summarize({k: np.asarray(v.values) for k, v in tr["posterior"].data_vars.items()})
    blas = None
    try:
        from threadpoolctl import threadpool_info
        blas = [{k: d.get(k) for k in ("internal_api", "num_threads", "version")} for d in threadpool_info()] or None
    except ImportError:
        pass
    return dict(sampling_s=round(sampling_s, 3), compile_s=round(compile_s, 2), **_diag(s),
                divergences=int(np.asarray(tr["sample_stats"]["diverging"].values).sum()),
                nutpie=nutpie.__version__, blas_libs=blas, summary=s if len(s) <= 200 else None)


def compare(key, n, dtypes, impls, blas, chains, tune, draws, seed, out, max_draw_bytes=2e9):
    """Sampling at ``n`` rows on one machine: ``sample(model, device="gpu")`` per dtype,
    ``sample(model)`` on ``chains`` CPU threads, and nutpie per BLAS setting. One record each."""
    from pytensor_mojo.sample import sample
    m = MODELS[FIVE[key][0]](n)
    dim = sum(int(np.prod(v.type.shape)) for v in m.value_vars)
    base = {"kind": "compare", "model": key, "n": n, "dim": dim, "chains": chains, "tune": tune, "draws": draws, "seed": seed}
    if chains * draws * dim * 8 > max_draw_bytes:
        # the Beta-Binomial has one parameter per group: its draws alone would not fit in memory
        k = f"compare|{key}|{n}|skipped|{tune}|{draws}"
        if not out.has(k):
            out.write(dict(base, key=k, impl="skipped",
                           reason=f"its draws ({dim:,} parameters x {chains * draws:,}) would take more than "
                                  f"{max_draw_bytes / 1e9:.0f} GB"))
        return
    runs = []
    for impl in impls:
        if impl == "gpu":
            runs += [("gpu", d) for d in dtypes]
        elif impl == "nutpie":
            runs += [("nutpie", b) for b in blas]
        else:
            runs.append((impl, None))
    for impl, opt in runs:
        k = f"compare|{key}|{n}|{impl}|{opt}|{tune}|{draws}"
        if out.has(k):
            continue
        rec = dict(base, key=k, impl=impl)
        if impl == "nutpie":
            r = subprocess.run([sys.executable, __file__, "--nutpie-worker", key, str(n), str(chains), str(tune),
                                str(draws), str(seed)], check=False, env=_blas_env(opt), capture_output=True, text=True)
            if r.returncode != 0:
                rec.update(blas_threads=opt, error=r.stderr[-2000:])
            else:
                rec.update(blas_threads=opt, **json.loads(r.stdout.strip().splitlines()[-1]))
        else:
            t0 = time.perf_counter()
            try:
                kw = {"device": "gpu", "gpu_dtype": opt} if impl == "gpu" else {}
                tree = sample(m, **kw, **_sample_kw(chains, tune, draws, seed))
            except NotImplementedError as e:
                out.write(dict(rec, dtype=opt, refused=str(e)))
                continue
            s = _summ_tree(tree)
            rec.update(dtype=opt or "float64", sampling_s=round(float(tree.attrs["sampling_time"]), 3),
                       wall_s=round(time.perf_counter() - t0, 1), **_diag(s),
                       divergences=int(np.asarray(tree["sample_stats"]["diverging"].values).sum()),
                       summary=s if len(s) <= 200 else None)
        out.write(rec)


def _rows(a):
    return int(float(a))


if __name__ == "__main__" and sys.argv[1:2] == ["--nutpie-worker"]:
    sys.path[:0] = [str(ROOT)]
    k, n, c, t, d, s = sys.argv[2], *map(_rows, sys.argv[3:8])
    print(json.dumps(nutpie_run(k, n, c, t, d, s)))
    sys.exit(0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("n", nargs="*", type=_rows, default=None,
                    help="data sizes (default: 1e4 1e5 1e6; --sweep: 1e4 to 3e6; --match: per model)")
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--match", action="store_true", help="posterior of the GPU path against the CPU path")
    ap.add_argument("--sweep", action="store_true", help="crossover sweep over row counts")
    ap.add_argument("--compare", action="store_true", help="sampling time against the CPU and nutpie")
    ap.add_argument("--models", default=None,
                    help="default: all of MODELS; --match: the five benchmark models; --sweep/--compare: "
                         + ",".join(LARGE_DATA))
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--tune", type=int, default=500)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--many-chains", type=int, default=1024, help="--match, many-chain path: chains")
    ap.add_argument("--repeats", type=int, default=5, help="--sweep: timing repeats per size")
    ap.add_argument("--min-s", type=float, default=0.2, help="--sweep: seconds of calls per timing")
    ap.add_argument("--dtypes", default=None, help="--compare: GPU precisions, e.g. float32,float64")
    ap.add_argument("--impls", default="gpu,cpu,nutpie", help="--compare: which samplers")
    ap.add_argument("--blas", default="1,default", help="--compare: nutpie BLAS thread settings")
    ap.add_argument("--out", default=None, help="append JSON records here (and skip those already in it)")
    ap.add_argument("--note", default="", help="stored with every record, e.g. 'machine not idle'")
    a = ap.parse_args()
    dtype = "float64" if a.float64 else "float32"
    if (a.match or a.sweep or a.compare) and is_apple() and (dtype == "float64" or "float64" in (a.dtypes or "")):
        sys.exit("Apple GPUs have no float64")
    out = Records(a.out, a.note)
    if a.match:
        for w in (a.models or ",".join(FIVE)).split(","):
            for n in a.n or [None]:
                k = f"match|{w}|{n or FIVE[w][2]}|{dtype}"
                if not out.has(k):
                    out.write(match(w, n, dtype, a.chains, a.tune, a.draws, a.seed, many_chains=a.many_chains))
        sys.exit(0)
    if a.sweep:
        for w in (a.models or ",".join(LARGE_DATA)).split(","):
            rows = []
            for n in a.n or SWEEP_N:
                k = f"sweep|{w}|{n}|{dtype}"
                if out.has(k):
                    continue
                r = sweep_point(w, n, dtype, repeats=a.repeats, min_s=a.min_s)
                out.write(r)
                rows.append(r)
            if rows:
                print(f"{w} {dtype}: GPU faster than 1 CPU thread from {crossover(rows, 'cpu1')}, "
                      f"than 4 threads from {crossover(rows, 'cpu4')}", flush=True)
        sys.exit(0)
    if a.compare:
        for w in (a.models or ",".join(LARGE_DATA)).split(","):
            for n in a.n or [1_000_000]:
                compare(w, n, (a.dtypes or dtype).split(","), a.impls.split(","), a.blas.split(","),
                        a.chains, a.tune, a.draws, a.seed, out)
        sys.exit(0)
    for w in (a.models or ",".join(k for k in MODELS if k not in ("hlr", "robust_studentt", "eight_schools"))).split(","):
        for n in a.n or [10_000, 100_000, 1_000_000]:
            if a.sample:
                print(json.dumps(sample(w, n, dtype, a.chains, a.tune, a.draws, a.seed)), flush=True)
                continue
            r = run(w, n, dtype)
            print(f"{w:<15} N={n:>10,} {dtype}  GPU {r['gpu_us']:9.1f} us  CPU {r['cpu_us']:9.1f} us  "
                  f"speedup {r['cpu_us'] / r['gpu_us']:5.2f}x  logp err {r['lp_err']:.1e}  grad err {r['grad_err']:.1e}  "
                  f"threads {r['gpu_threads']}  values/row {r['values_per_row']}", flush=True)
