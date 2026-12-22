"""Many chains on the GPU, generated from a PyMC model (pytensor_mojo.gpu_chains): the device
logp-and-gradient function against the CPU kernel, and the HMC posterior against NUTS on the CPU.
Skipped when no supported GPU, except the ``float64-cpu_target`` cases: the same kernels built with
``target="cpu"`` and run on the CPU (tests/conftest.py), which need only ``mojo``."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "gpu")]
# (dtype, tolerance, target): float64 also on the CPU target, where no float64 GPU is needed
CASES = [pytest.param("float32", 2e-5, "gpu", id="float32-gpu"),
         pytest.param("float64", 1e-10, "gpu", id="float64-gpu"),
         pytest.param("float64", 1e-10, "cpu", id="float64-cpu_target")]
TARGETS = [pytest.param("gpu", id="gpu"), pytest.param("cpu", id="float64-cpu_target")]
FIVE = ["eight_schools", "hierarchical_logistic", "robust_studentt", "poisson_glm", "beta_binomial"]


@pytest.fixture(scope="module")
def gpu():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], check=False, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"Mojo GPU unavailable: {(r.stdout + r.stderr)[-300:]}")


def _dtype():
    return "float32" if sys.platform == "darwin" else "float64"


@pytest.mark.parametrize("dtype,tol,target", CASES, indirect=["target"])
@pytest.mark.parametrize("which", FIVE)
def test_device_logp_and_gradient_match_cpu_kernel(target, which, dtype, tol):
    import chains_check
    lp_err, grad_err = chains_check.kernel_errors(which, dtype, points=32, target=target)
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


def _uniform(a, b, c, d):
    """gpu_chains' counter-based uniform, in uint32 arithmetic."""
    M = 0xFFFFFFFF
    x = (a * 0x9E3779B1 + b) & M
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & M
    x = ((x + c) * 0xC2B2AE35) & M
    x = ((x ^ (x >> 13)) * 0x27D4EB2F) & M
    x = ((x + d) * 0x165667B1) & M
    x ^= x >> 16
    x = (x * 0x9E3779B1) & M
    x ^= x >> 15
    return ((x >> 8) + 0.5) * 5.9604644775390625e-08


def _std_normal(u):
    q = u - 0.5
    if -0.47575 < q < 0.47575:
        r = q * q
        return (((((-39.69683028665376 * r + 220.9460984245205) * r + -275.9285104469687) * r
                  + 138.3577518672690) * r + -30.66479806614716) * r + 2.506628277459239) * q / (
            ((((-54.47609879822406 * r + 161.5858368580409) * r + -155.6989798598866) * r
              + 66.80131188771972) * r + -13.28068155288572) * r + 1)
    r = np.sqrt(-2 * np.log(u if q < 0 else 1 - u))
    x = (((((-0.007784894002430293 * r + -0.3223964580411365) * r + -2.400758277161838) * r
           + -2.549732539343734) * r + 4.374664141464968) * r + 2.938163982698783) / (
        (((0.007784695709041462 * r + 0.3224671290700398) * r + 2.445134137142996) * r
         + 3.754408661907416) * r + 1)
    return x if q < 0 else -x


def _hmc_reference(f, Q, minv, eps0, n_leap, iterations, seed):
    """The many-chain transition (``_mc_step``) in numpy on the CPU kernel ``f``."""
    Q = Q.copy()
    D = Q.shape[1]
    out = []
    for c in range(Q.shape[0]):
        q = Q[c].copy()
        rc, lp, g = f(q)
        lp = lp if rc == 0 else np.nan
        div = 0
        for it in iterations:
            bad = np.isnan(lp)
            eps = eps0 * (0.8 + 0.4 * _uniform(seed, it, c, D))
            pk = np.array([_std_normal(_uniform(seed, it, c, k)) for k in range(D)]) / np.sqrt(minv)
            h0 = -lp + 0.5 * np.sum(pk * pk * minv)
            p, x, gx, lx = pk + g * (0.5 * eps), q.copy(), g.copy(), lp
            for i in range(n_leap):
                x = x + p * minv * eps
                rc, lx, gx = f(x)
                bad = bad or rc != 0
                p = p + gx * (eps if i + 1 < n_leap else 0.5 * eps)
            dh = h0 - (-lx + 0.5 * np.sum(p * p * minv))
            a = 0.0
            if not bad and not np.isnan(dh):
                a = 1.0 if dh >= 0 else np.exp(dh)
            div += bool(bad or not dh > -1000)
            if _uniform(seed, it, c, D + 1) < a:
                q, lp, g = x, lx, gx
        out.append((q, div))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


@pytest.mark.parametrize("dtype,target", [pytest.param("float64", "gpu", id="float64-gpu"),
                                          pytest.param("float64", "cpu", id="float64-cpu_target")],
                         indirect=["target"])
def test_hmc_transition_matches_a_reference(target, dtype):
    """Every chain's position and divergence count after a few transitions equal a numpy
    reference of the transition on the CPU kernel: the momentum draw, the leapfrog steps with a
    diagonal mass matrix, the accept decision and the stored gradient carried between steps."""
    import chains_check

    from pytensor_mojo import gpu_chains as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    from pytensor_mojo.sample import initial_point
    m = chains_check.models()["eight_schools"]()
    cm = gc.compile_model_chains(m, f"tmc_ref_{dtype}_{target}", dtype, target=target)
    cso, cdata = compile_model_capi(m, "tmc_ref_c")[:2]
    cpu = CapiModel(cso, "tmc_ref_c", cdata)
    D = cm.dim
    q0 = initial_point(m) + np.random.default_rng(0).uniform(-1, 1, size=(32, D))
    minv = np.linspace(0.5, 1.5, D)
    try:
        cm.start(q0)
        for it in range(6):
            cm.step(0.1, 5, it, 11, minv, count_divergent=True)
        pos, div = cm.positions(), cm.divergent()
    finally:
        cm.close()
    ref, rdiv = _hmc_reference(cpu, q0, minv, 0.1, 5, range(6), 11)
    assert not np.array_equal(ref, q0)                 # the chains moved
    np.testing.assert_allclose(pos, ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(div, rdiv)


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
    x, _info = gc.sample_chains(m, chains=512, tune=200, draws=100, dtype=_dtype(), name="tmc_invalid_s")
    assert x.shape == (512, 100, 1) and (x > 0).all()
    assert abs(x.mean() - np.sqrt(2 / np.pi)) < 0.03


def test_divergences_are_counted_on_the_device(gpu):
    """Centered eight schools diverges in the neck of its funnel; a normal mean model does not."""
    import pymc as pm

    from pytensor_mojo import eight_schools_ref as es
    from pytensor_mojo import gpu_chains as gc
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


@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_small_multivariate_model_runs_on_the_device(target):
    """An LKJ prior and a multivariate normal likelihood: small matrices are unrolled to scalars."""
    import pymc as pm

    from pytensor_mojo import gpu_chains as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    dtype = _dtype() if target == "gpu" else "float64"
    with pm.Model() as m:
        chol, _, _ = pm.LKJCholeskyCov("L", n=3, eta=np.float64(2), sd_dist=pm.HalfNormal.dist(np.float64(1)))
        pm.MvNormal("x", mu=np.zeros(3), chol=chol, observed=np.random.default_rng(0).normal(size=(20, 3)))
    cm = gc.compile_model_chains(m, f"tmc_lkj_{dtype}_{target}", dtype, target=target)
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
    from pytensor_mojo import eight_schools_ref as es
    from pytensor_mojo import gpu_chains as gc
    tree, _info = gc.sample_chains(es.build_model(), chains=64, tune=200, draws=50, dtype=_dtype(),
                                  name="tmc_es8_tree", return_inferencedata=True)
    post = tree["posterior"]
    assert post.sizes["chain"] == 64 and post.sizes["draw"] == 50
    assert float(post["tau"].min()) > 0 and tree.attrs["device"].startswith("gpu")
