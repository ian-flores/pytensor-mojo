"""Many chains on the GPU, generated from a PyMC model (pytensor_mojo.gpu_chains): the device
logp-and-gradient function against the CPU kernel, and the HMC posterior against NUTS on the CPU.
Skipped when no supported GPU."""
import pathlib, subprocess, sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "gpu")]
DTYPES = [("float32", 2e-5), ("float64", 1e-10)]
FIVE = ["eight_schools", "hierarchical_logistic", "robust_studentt", "poisson_glm", "beta_binomial"]


@pytest.fixture(scope="module")
def gpu():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"Mojo GPU unavailable: {(r.stdout + r.stderr)[-300:]}")


def _dtype():
    return "float32" if sys.platform == "darwin" else "float64"


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("which", FIVE)
def test_device_logp_and_gradient_match_cpu_kernel(gpu, which, dtype, tol):
    if dtype == "float64" and sys.platform == "darwin":
        pytest.skip("Apple GPUs have no float64")
    import chains_check
    lp_err, grad_err = chains_check.kernel_errors(which, dtype, points=32)
    assert lp_err < tol and grad_err < tol


@pytest.mark.parametrize("which", ["eight_schools", "beta_binomial"])
def test_many_chain_posterior_matches_cpu_nuts(gpu, which):
    from nuts_bench.runners import BIN
    if not BIN.exists():
        pytest.skip("build sampler: pixi run build-sampler")
    import chains_check
    r = chains_check.compare(which, _dtype(), chains=1024, tune=300, draws=200, cpu_draws=5000)
    assert r["gpu_draws"] == 204800
    assert r["max_mean_diff_in_sd"] < 0.06, r
    assert r["max_sd_ratio_off"] < 0.08, r
    assert 0.7 < r["mean_accept"] < 0.9, r


def test_invalid_points_are_reported_and_rejected(gpu):
    import pymc as pm
    from pytensor_mojo import gpu_chains as gc
    with pm.Model() as m:
        # no transform: negative values are outside the support
        pm.HalfNormal("s", np.float64(1), default_transform=None, initval=np.float64(1.0))
    cm = gc.compile_model_chains(m, "tmc_invalid", _dtype())
    try:
        lp, _ = cm.logp_grad(np.array([[0.5], [-0.5]]))
        assert np.isfinite(lp[0]) and not np.isfinite(lp[1])
    finally:
        cm.close()
    x, info = gc.sample_chains(m, chains=512, tune=200, draws=100, dtype=_dtype(), name="tmc_invalid_s")
    assert x.shape == (512, 100, 1) and (x > 0).all()
    assert abs(x.mean() - np.sqrt(2 / np.pi)) < 0.03


def test_divergences_are_counted_on_the_device(gpu):
    """Centered eight schools diverges in the neck of its funnel; a normal mean model does not."""
    import pymc as pm
    from pytensor_mojo import eight_schools_ref as es, gpu_chains as gc
    with pm.Model() as centered:
        mu = pm.Normal("mu", np.float64(0), np.float64(5))
        tau = pm.HalfCauchy("tau", np.float64(5))
        theta = pm.Normal("theta", mu, tau, shape=8)
        pm.Normal("y", theta, sigma=es.SIGMA, observed=es.Y)
    _, info = gc.sample_chains(centered, chains=512, tune=200, draws=100, dtype=_dtype(), name="tmc_div_c")
    assert info["divergent_per_chain"].shape == (512,)
    assert info["n_divergent"] == int(info["divergent_per_chain"].sum())
    assert info["n_divergent"] > 50, info["n_divergent"]
    with pm.Model() as normal:
        m = pm.Normal("m", np.float64(0), np.float64(10))
        pm.Normal("y", m, np.float64(1), observed=np.random.default_rng(0).normal(1.0, 1.0, size=50))
    _, info = gc.sample_chains(normal, chains=512, tune=200, draws=100, dtype=_dtype(), name="tmc_div_n")
    assert info["n_divergent"] <= 2, info["n_divergent"]


def test_small_multivariate_model_runs_on_the_device(gpu):
    """An LKJ prior and a multivariate normal likelihood: small matrices are unrolled to scalars."""
    import pymc as pm
    from pytensor_mojo import gpu_chains as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    dtype = _dtype()
    with pm.Model() as m:
        chol, _, _ = pm.LKJCholeskyCov("L", n=3, eta=np.float64(2), sd_dist=pm.HalfNormal.dist(np.float64(1)))
        pm.MvNormal("x", mu=np.zeros(3), chol=chol, observed=np.random.default_rng(0).normal(size=(20, 3)))
    cm = gc.compile_model_chains(m, f"tmc_lkj_{dtype}", dtype)
    cso, cdata = compile_model_capi(m, "tmc_lkj_c")[:2]
    cpu = CapiModel(cso, "tmc_lkj_c", cdata)
    Q = np.random.default_rng(0).normal(scale=0.3, size=(16, cm.dim))
    try:
        lp, g = cm.logp_grad(Q)
    finally:
        cm.close()
    tol = 2e-5 if dtype == "float32" else 1e-10
    for i in range(16):
        rc, l, gr = cpu(Q[i])
        assert rc == 0 and abs(lp[i] - l) / abs(l) < tol
        assert np.max(np.abs(g[i] - gr)) / np.max(np.abs(gr)) < tol


def test_model_needing_a_function_without_a_device_version_is_refused(gpu):
    import pymc as pm
    from pytensor_mojo import gpu_chains as gc
    with pm.Model() as m:
        k = pm.HalfNormal("k", np.float64(2))
        mu = pm.Normal("mu", np.float64(0), np.float64(1))
        pm.VonMises("y", mu=mu, kappa=k, observed=np.random.default_rng(0).vonmises(0.3, 2.0, size=50))
    with pytest.raises(NotImplementedError, match="many-chain GPU: no device implementation of sive0"):
        gc.compile_model_chains(m, "tmc_vonmises", _dtype())


def test_sample_chains_returns_a_datatree_on_request(gpu):
    from pytensor_mojo import eight_schools_ref as es, gpu_chains as gc
    tree, info = gc.sample_chains(es.build_model(), chains=64, tune=200, draws=50, dtype=_dtype(),
                                  name="tmc_es8_tree", return_inferencedata=True)
    post = tree["posterior"]
    assert post.sizes["chain"] == 64 and post.sizes["draw"] == 50
    assert float(post["tau"].min()) > 0 and tree.attrs["device"].startswith("gpu")
