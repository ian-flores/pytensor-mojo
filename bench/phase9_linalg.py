"""Phase 9: linear-algebra census models (MvNormal, LKJ, exact GPs) through ndcodegen.

Models (all built with stock PyMC, nothing hand-written):
  * MvNormal with a fixed covariance, N=5, 40 rows           (SolveTriangular on a constant factor)
  * MvNormal with chol from LKJCholeskyCov, N=3, 60 rows     (fill_triangular indexing, diag ops)
  * marginal GP, pm.gp.Marginal + ExpQuad, N=40             (Cholesky of a computed covariance)
  * latent GP, pm.gp.Latent + ExpQuad, Poisson, N=30        (non-centred f = L v, jitter 1e-6)

For each model: ``missing_ops`` before and after the linalg ops, logp / dlogp vs PyMC on 20
points, and the per-eval logp + gradient time of the Mojo kernel (Rust driver, --bench-evals)
against PyTensor's numba backend (Phase 2 methodology). No sampling: that is in
tests/test_linalg_models.py. Usage: python bench/phase9_linalg.py [--no-timing]
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pymc as pm
import pytensor.tensor as pt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "bench" / "posteriordb")]

f64 = np.float64


def mvn_fixed(N=5, n=40, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N))
    cov = A @ A.T + N * np.eye(N)
    y = rng.multivariate_normal(np.arange(N, dtype=float), cov, size=n)
    with pm.Model() as m:
        mu = pm.Normal("mu", f64(0), f64(5), shape=N)
        pm.MvNormal("y", mu=mu, cov=cov, observed=y)
    return m


def mvn_lkj(N=3, n=60, seed=1):
    rng = np.random.default_rng(seed)
    C = np.array([[1, .5, .2], [.5, 1, -.3], [.2, -.3, 1]])[:N, :N]
    sd = np.array([1., 2., .5])[:N]
    y = rng.multivariate_normal(np.zeros(N), C * np.outer(sd, sd), size=n)
    with pm.Model() as m:
        chol, _, _ = pm.LKJCholeskyCov("chol", n=N, eta=f64(2.0), sd_dist=pm.Exponential.dist(f64(1.0), shape=N),
                                       compute_corr=True)
        mu = pm.Normal("mu", f64(0), f64(3), shape=N)
        pm.MvNormal("y", mu=mu, chol=chol, observed=y)
    return m


def _gp_inputs(N, seed):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0, 10, N))[:, None]
    return X, np.sin(X[:, 0]), rng


def gp_marginal(N=40, seed=2):
    X, f, rng = _gp_inputs(N, seed)
    y = f + rng.normal(scale=0.3, size=N)
    with pm.Model() as m:
        ell = pm.Gamma("ell", alpha=f64(2), beta=f64(1))
        eta = pm.HalfNormal("eta", f64(2))
        sigma = pm.HalfNormal("sigma", f64(1))
        gp = pm.gp.Marginal(cov_func=eta ** 2 * pm.gp.cov.ExpQuad(1, ls=ell))
        gp.marginal_likelihood("y", X=X, y=y, sigma=sigma)
    return m


def gp_latent(N=30, seed=3):
    X, f, rng = _gp_inputs(N, seed)
    y = rng.poisson(np.exp(f))
    with pm.Model() as m:
        ell = pm.Gamma("ell", alpha=f64(2), beta=f64(1))
        eta = pm.HalfNormal("eta", f64(1))
        gp = pm.gp.Latent(cov_func=eta ** 2 * pm.gp.cov.ExpQuad(1, ls=ell))
        fv = gp.prior("f", X=X)
        pm.Poisson("y", mu=pt.exp(fv), observed=y)
    return m


MODELS = {"mvn_fixed": mvn_fixed, "mvn_lkj": mvn_lkj, "gp_marginal": gp_marginal, "gp_latent": gp_latent}

# logp / dlogp tolerance against PyMC (CONTRIBUTING: 1e-10 unless justified).
# gp_latent: pm.gp.Latent adds jitter 1e-6, so cond(K) is about 1e7 and the Cholesky factor
# is only determined to about cond(K) * eps relative. Against a 50-digit reference, LAPACK's
# factor and the Mojo factor are both off by 1e-11 to 1e-10 (relative, worst entry), and
# PyMC's own logp / gradient move by 8e-11 / 2e-8 when the inputs are nudged by 1 ulp. Mojo
# agrees with PyMC to 7e-10 / 4e-8, so the check uses 1e-8.
RTOL = {"mvn_fixed": 1e-10, "mvn_lkj": 1e-10, "gp_marginal": 1e-10, "gp_latent": 1e-8}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-timing", action="store_true")
    a = ap.parse_args()
    from phase2_nuts import mojo_kernel_us, numba_kernel_us
    from sweep import check_vs_pymc, optimized_graph

    from pytensor_mojo import ndcodegen_ext
    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import compile_model_capi
    rows = []
    for name, build in MODELS.items():
        model = build()
        fg, dim = optimized_graph(model)
        ndcodegen_ext.DISABLED = True
        before = missing_ops(fg)
        ndcodegen_ext.DISABLED = False
        after = missing_ops(fg)
        sym = f"p9_{name}"
        so, data, dim, _ = compile_model_capi(model, sym)
        chk = check_vs_pymc(model, so, sym, data, dim, rtol=RTOL[name])
        r = {"model": name, "dim": dim, "missing_without_ext": before[0] + before[1], "missing": after[0] + after[1],
                 "pymc_check": chk}
        if not a.no_timing:
            r["kernel_us"] = {"mojo": mojo_kernel_us(so, sym, data), "numba": numba_kernel_us(model)}
        rows.append(r)
        print(json.dumps(r, default=float), flush=True)


if __name__ == "__main__":
    main()
