"""Phase 9 census models (bench/phase9_linalg.py): MvNormal, LKJ and exact GPs vs PyMC and nutpie.

logp / dlogp against PyMC on 20 points at rtol 1e-10, except gp_latent at 1e-8: its covariance
has jitter 1e-6 (cond about 1e7), and the justification is next to ``RTOL`` in
bench/phase9_linalg.py. The marginal GP and the LKJ MvNormal are also sampled and compared
with nutpie in the unconstrained space (means within a limit corrected for the number of
coordinates, sd within 20%, a miss retried once with a new seed; see
``nuts_bench.runners.assert_posteriors_agree``).
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "bench" / "posteriordb")]
from phase4_sampling import nutpie_unconstrained, run_nutpie_u  # noqa: E402
from phase9_linalg import MODELS, RTOL  # noqa: E402
from sweep import check_vs_pymc, optimized_graph  # noqa: E402

from nuts_bench.runners import BIN, assert_posteriors_agree, compile_nutpie, summarize  # noqa: E402
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import compile_model_capi  # noqa: E402

_cache = {}


def _compiled(name):
    if name not in _cache:
        model = MODELS[name]()
        sym = f"t9_{name}"
        so, data, dim, _ = compile_model_capi(model, sym)
        _cache[name] = (model, sym, so, data, dim)
    return _cache[name]


@pytest.mark.parametrize("name", list(MODELS))
def test_model_matches_pymc(name):
    model = MODELS[name]()
    fg, _ = optimized_graph(model)
    assert missing_ops(fg) == ([], [])
    model, sym, so, data, dim = _compiled(name)
    chk = check_vs_pymc(model, so, sym, data, dim, rtol=RTOL[name])
    print(name, chk)
    assert chk["n_points"] == 20 and chk["n_finite"] == 20, chk
    assert chk["match"], chk


@pytest.mark.skipif(not BIN.exists(), reason="build sampler: pixi run build-sampler")
@pytest.mark.parametrize("name", ["gp_marginal", "mvn_lkj"])
def test_posterior_matches_nutpie(name):
    model, sym, _so, _data, _dim = _compiled(name)
    from pytensor_mojo.sample import sample
    cmn, _ = compile_nutpie(model)

    def run(seed):
        raw = sample(model, chains=4, tune=1000, draws=1000, seed=seed, name=sym, return_raw=True)
        draws = np.stack([np.asarray(c["draws"]).reshape(c["n_draws"], raw["dim"]) for c in raw["chains"]])
        divergences = sum(c["divergences"] for c in raw["chains"])
        sm = summarize({"x": draws})
        tr, _ = run_nutpie_u(cmn, model, 4, seed)
        sn = summarize({"x": nutpie_unconstrained(tr, model)})
        assert divergences <= max(20, 3 * int(tr["sample_stats"]["diverging"].values.sum()))
        for k in sm:
            assert sm[k]["rhat"] < 1.01 and sm[k]["ess_bulk"] > 400, (name, k, sm[k])
        return sm, sn

    # means within a Bonferroni-corrected limit, sd within 20%, retried once with a new seed
    assert_posteriors_agree(run, 11, label=name)


def test_posterior_agreement_check_retries_once_and_reports_cpu():
    from nuts_bench.runners import RETRY_SEED_OFFSET, mean_z_limit
    assert 4.1 < mean_z_limit(3) < 4.2 and 4.3 < mean_z_limit(9) < 4.4 and 5.0 < mean_z_limit(202) < 5.1

    def summ(z):     # 9 coordinates, mcse 0.01 each: combined se 0.01 * sqrt(2)
        return ({f"x[{j}]": {"mean": z * 0.01 * np.sqrt(2) if j == 4 else 0.0, "sd": 1.0, "mcse": 0.01} for j in range(9)},
                {f"x[{j}]": {"mean": 0.0, "sd": 1.0, "mcse": 0.01} for j in range(9)})

    seen = []

    def run_of(z_by_seed):
        def run(seed):
            seen.append(seed)
            return summ(z_by_seed[seed])
        return run

    assert_posteriors_agree(run_of({11: 4.0}), 11)                       # under the limit: one run
    assert seen == [11]
    seen.clear()
    assert_posteriors_agree(run_of({11: 4.6, 11 + RETRY_SEED_OFFSET: 1.0}), 11)    # issue #77: retried
    assert seen == [11, 11 + RETRY_SEED_OFFSET]
    with pytest.raises(AssertionError, match=r"(?s)two independent runs on .+seed 11:.+x\[4\]: mean .* z \+4\.60"):
        assert_posteriors_agree(run_of({11: 4.6, 11 + RETRY_SEED_OFFSET: 4.5}), 11, label="m")


# ------------------------------------------------------------------ issue #23: general linear algebra
import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

f64 = np.float64


def det_potential(seed=4):
    """A free 3x3 matrix with log |det M| in a Potential (Det; its gradient uses MatrixInverse)."""
    rng = np.random.default_rng(seed)
    c = rng.normal(size=3)
    y = (2 * np.eye(3) + 0.3 * rng.normal(size=(3, 3))) @ c + rng.normal(scale=0.2, size=3)
    with pm.Model() as m:
        M = pm.Normal("M", mu=2 * np.eye(3), sigma=f64(0.5), shape=(3, 3))
        pm.Potential("logabsdet", pt.log(pt.abs(pt.linalg.det(M))))
        pm.Normal("y", mu=M @ c, sigma=f64(0.2), observed=y)
    return m


def solve_regression(N=4, n=12, seed=5):
    """y ~ Normal(solve(M, b)): general Solve, whose gradient is LUFactor + triangular solves."""
    rng = np.random.default_rng(seed)
    with pm.Model() as m:
        D = pm.Normal("D", mu=0.0, sigma=f64(0.3), shape=(N, N))
        b = pm.Normal("b", mu=0.0, sigma=f64(1.0), shape=(N, n))
        M = 3.0 * np.eye(N) + D
        pm.Normal("y", mu=pt.linalg.solve(M, b), sigma=f64(0.5), observed=rng.normal(size=(N, n)))
    return m


def mvn_manual(N=4, n=25, seed=6):
    """A hand-written MvNormal logp with an AR(1) covariance: slogdet and a pos solve."""
    rng = np.random.default_rng(seed)
    lag = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :]).astype(float)
    y = rng.multivariate_normal(np.zeros(N), 0.6 ** lag, size=n)
    with pm.Model() as m:
        sd = pm.HalfNormal("sd", f64(2.0), shape=N)
        rho = pm.Uniform("rho", f64(-0.9), f64(0.9))
        S = pt.outer(sd, sd) * rho ** lag
        _, logabsdet = pt.linalg.slogdet(S)
        quad = pt.sum(y.T * pt.linalg.solve(S, y.T, assume_a="pos"))
        pm.Potential("ll", -0.5 * n * logabsdet - 0.5 * quad)
    return m


def mvn_batched_cov(N=3, n=20, seed=7):
    """pm.MvNormal with a batch of two covariances: Blockwise Cholesky / triangular solve."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(n, 2, N))
    with pm.Model() as m:
        sd = pm.HalfNormal("sd", f64(1.0), shape=(2, N))
        corr = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]])
        cov = sd[:, :, None] * corr * sd[:, None, :]
        pm.MvNormal("y", mu=np.zeros(N), cov=cov, observed=y)
    return m


GENERAL = {"det_potential": det_potential, "solve_regression": solve_regression, "mvn_manual": mvn_manual,
               "mvn_batched_cov": mvn_batched_cov}


@pytest.mark.parametrize("name", list(GENERAL))
def test_general_linalg_model_matches_pymc(name):
    model = GENERAL[name]()
    fg, _ = optimized_graph(model)
    assert missing_ops(fg) == ([], [])
    sym = f"t23_{name}"
    so, data, dim, _ = compile_model_capi(model, sym)
    chk = check_vs_pymc(model, so, sym, data, dim, rtol=1e-10)
    print(name, chk)
    assert chk["n_points"] == 20 and chk["n_finite"] == 20, chk
    assert chk["match"], chk
