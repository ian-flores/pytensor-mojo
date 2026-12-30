"""Run eight-schools (and other models) with Mojo+nuts-rs and with nutpie (numba backend).

Both use nuts-rs 0.18.3 with identical settings (diag mass matrix, maxdepth 10,
target_accept 0.8); the only difference is the logp+grad implementation and the
storage/Python glue around the sampler.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "sampler" / "target" / "release" / "mojo-nuts"
CAPI = ROOT / "mojo_capi"


def run_mojo(lib, model, chains=4, tune=1000, draws=1000, seed=1, cores=None, data=None, extra=(),
             *, trace_dim=None):
    """Return dict with draws (chains, draws, dim) unconstrained + stats from the Rust driver.

    With ``trace_dim``, return the driver response for raw_to_datatree instead,
    using the public sampler's binary threshold and avoiding a redundant stack.
    ``extra``: further mojo-nuts arguments, e.g. ``("--mass-matrix", "low-rank")``.
    """
    with tempfile.TemporaryDirectory() as d:
        out = pathlib.Path(d) / "out.json"
        cmd = [str(BIN), "--lib", str(lib), "--model", model, "--chains", str(chains),
               "--tune", str(tune), "--draws", str(draws), "--seed", str(seed),
               "--cores", str(cores or chains), "--out", str(out)]
        if data is not None:
            dp = pathlib.Path(d) / "data.f64"
            np.ascontiguousarray(data, dtype="<f8").tofile(dp)
            cmd += ["--data", str(dp)]
        cmd += list(extra)
        if trace_dim is not None:
            from pytensor_mojo.sample import _BINARY_DRAW_VALUES, _read_draws

            packed = chains * draws * trace_dim >= _BINARY_DRAW_VALUES
            if packed:
                path = pathlib.Path(d) / "draws.f64"
                cmd += ["--draws-out", str(path)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        r = json.loads(out.read_text())
        if trace_dim is not None:
            if packed:
                _read_draws(r, path, chains, draws, trace_dim)
            return r
    dim = r["dim"]
    r["draws"] = np.stack([np.asarray(c["draws"]).reshape(c["n_draws"], dim) for c in r["chains"]])
    r["divergences"] = sum(c["divergences"] for c in r["chains"])
    r["n_steps_total"] = sum(c["n_steps_total"] for c in r["chains"])
    return r


def es8_constrained(u):
    """u: (chains, draws, 10) unconstrained -> dict of (chains, draws[, 8]) arrays."""
    mu, tau = u[..., 0], np.exp(u[..., 1])
    return {"mu": mu, "tau": tau, "theta": mu[..., None] + tau[..., None] * u[..., 2:]}


def compile_nutpie(model):
    import nutpie
    t = time.perf_counter()
    cm = nutpie.compile_pymc_model(model, backend="numba")
    return cm, time.perf_counter() - t


def run_nutpie(cm, chains=4, tune=1000, draws=1000, seed=1, cores=None, raw=False):
    """Sample with nutpie. raw=True skips building the xarray DataTree (sampler time only)."""
    import nutpie
    t = time.perf_counter()
    tr = nutpie.sample(cm, chains=chains, tune=tune, draws=draws, seed=seed, cores=cores or chains,
                       progress_bar=False, return_raw_trace=raw, store_unconstrained=False)
    sec = time.perf_counter() - t
    return tr, sec


def nutpie_posterior(tr):
    post = tr["posterior"]
    ss = tr["sample_stats"]
    out = {k: np.asarray(post[k].values) for k in post.data_vars}
    nsteps = ss["n_steps"].values
    div = int(np.asarray(ss["diverging"].values).sum())
    warm = tr["warmup_sample_stats"]["n_steps"].values if "warmup_sample_stats" in tr.children else 0
    return out, div, int(np.sum(nsteps) + np.sum(warm))


def summarize(post):
    """Per-scalar mean, sd, mcse(mean), ess_bulk, rhat. post: name -> (chains, draws[, k])."""
    import arviz_stats as azs
    rows = {}
    for name, a in post.items():
        a = np.asarray(a)
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        for j in range(flat.shape[2]):
            x = flat[:, :, j]
            key = name if flat.shape[2] == 1 else f"{name}[{j}]"
            rows[key] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                             "mcse": float(azs.mcse(x)), "ess_bulk": float(azs.ess(x, method="bulk")),
                             "rhat": float(azs.rhat(x)) if len(x) > 1 else None}
    return rows


# Comparing two samplers' posterior means (issue #77). z = (mean_a - mean_b) / hypot(mcse_a, mcse_b)
# is close to N(0, 1) when both sample the same posterior (measured on an M1 over 40 seeds for
# gp_marginal, mvn_lkj, eight schools and hlr: pooled sd 1.0). A fixed seed does not fix the draws across machines: a different CPU or
# libm takes a different floating-point path, so every platform and Python in CI is in effect
# a fresh seed. The limit is therefore Bonferroni-corrected for the number of coordinates, and
# a miss is retried once with a new seed for both samplers; the check fails only if both runs
# miss. False failures per check: MEAN_ALPHA ** 2 = 1e-8 if z ~ N(0, 1); about 5e-6 (3e-5 for
# 202 coordinates) if every MCSE were 20% too small, the worst ratio seen on one coordinate.
# A bias of 7 combined MCSE in one coordinate still fails both runs 95-99% of the time.
MEAN_ALPHA = 1e-4
RETRY_SEED_OFFSET = 1000


def mean_z_limit(n, alpha=MEAN_ALPHA):
    """|z| limit for n coordinates so that P(any |z| > limit) = alpha when every z ~ N(0, 1)."""
    from scipy.stats import norm
    return float(norm.isf(alpha / (2 * n)))


def posterior_disagreements(sm, sn, alpha=MEAN_ALPHA, sd_rtol=0.2):
    """Coordinates where summaries ``sm`` and ``sn`` (from ``summarize``) disagree: mean beyond
    ``mean_z_limit(len(sm), alpha)`` combined MCSE, or sd off by more than ``sd_rtol``."""
    lim = mean_z_limit(len(sm), alpha)
    bad = []
    for k in sm:
        a, b = sm[k], sn[k]
        z = (a["mean"] - b["mean"]) / np.hypot(a["mcse"], b["mcse"])
        if not abs(z) < lim:
            bad.append(f"{k}: mean {a['mean']:.5g} vs {b['mean']:.5g}, z {z:+.2f} (limit {lim:.2f})")
        if not abs(a["sd"] - b["sd"]) < sd_rtol * b["sd"]:
            bad.append(f"{k}: sd {a['sd']:.5g} vs {b['sd']:.5g} (more than {sd_rtol:.0%} apart)")
    return bad


def cpu_name():
    """The processor's model name, for failure messages (runs differ between CPUs)."""
    import platform
    import sys
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, check=False,
                                  text=True).stdout.strip() or platform.machine()
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "cpu model")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def assert_posteriors_agree(run, seed, alpha=MEAN_ALPHA, sd_rtol=0.2, label=""):
    """``run(seed) -> (sm, sn)`` samples both samplers and summarizes them. Passes if the run
    with ``seed`` agrees; otherwise reruns with ``seed + RETRY_SEED_OFFSET`` and fails only if
    that run disagrees too. Returns the agreeing ``(sm, sn)``."""
    misses = []
    for s in (seed, seed + RETRY_SEED_OFFSET):
        sm, sn = run(s)
        bad = posterior_disagreements(sm, sn, alpha, sd_rtol)
        if not bad:
            if misses:
                print(f"{label}: seed {seed} missed, seed {s} agreed:", *misses[0][1], sep="\n  ")
            return sm, sn
        misses.append((s, bad))
    msg = "\n".join(f"seed {s}:\n  " + "\n  ".join(b) for s, b in misses)
    raise AssertionError(f"{label}: posteriors disagree in two independent runs on {cpu_name()}\n{msg}")


def es8_from_nutpie(post):
    mu, tau, tt = post["mu"], post["tau"], post["theta_tilde"]
    return {"mu": mu, "tau": tau, "theta": mu[..., None] + tau[..., None] * tt}
