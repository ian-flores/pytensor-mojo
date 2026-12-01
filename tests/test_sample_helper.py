"""pytensor_mojo.sample: PyMC model -> generated Mojo -> mojo-nuts -> ArviZ DataTree."""
import pathlib, sys
import numpy as np
import pymc as pm
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.sample import find_sampler, sample  # noqa: E402

try:
    find_sampler()
    HAVE = True
except FileNotFoundError:
    HAVE = False


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_sample_returns_datatree_with_constrained_values():
    rng = np.random.default_rng(0)
    y = rng.normal(3.0, 2.0, size=200)
    with pm.Model(name="quick") as m:
        mu = pm.Normal("mu", np.float64(0), np.float64(10))
        sigma = pm.HalfNormal("sigma", np.float64(5))
        pm.Deterministic("prec", 1 / sigma ** 2)
        pm.Normal("y", mu, sigma, observed=y)
    idata = sample(m, chains=2, tune=500, draws=400, seed=3)
    post = idata["posterior"]
    assert set(post.data_vars) >= {"quick::mu", "quick::sigma", "quick::prec"}
    assert post["quick::mu"].shape == (2, 400)
    assert (post["quick::sigma"].values > 0).all()           # constrained (back-transformed)
    np.testing.assert_allclose(post["quick::prec"].values, 1 / post["quick::sigma"].values ** 2)
    assert abs(float(post["quick::mu"].mean()) - y.mean()) < 0.5
    assert abs(float(post["quick::sigma"].mean()) - y.std()) < 0.4
    ss = idata["sample_stats"]
    assert ss["diverging"].shape == (2, 400) and ss["n_steps"].values.min() >= 1
    assert idata.attrs["sampling_time"] > 0
    import arviz_stats as azs
    assert float(azs.rhat(post["quick::mu"].values)) < 1.02


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_target_accept_is_passed_to_the_sampler():
    y = np.random.default_rng(1).normal(0.0, 1.0, size=50)
    with pm.Model(name="ta") as m:
        mu = pm.Normal("mu", np.float64(0), np.float64(10))
        pm.Normal("y", mu, np.float64(1), observed=y)
    lo = sample(m, chains=1, tune=300, draws=50, seed=1, target_accept=0.6, return_raw=True)
    hi = sample(m, chains=1, tune=300, draws=50, seed=1, target_accept=0.99, return_raw=True)
    get = lambda r: r["settings"]["adapt_options"]["step_size_settings"]["target_accept"]  # noqa: E731
    assert (get(lo), get(hi)) == (0.6, 0.99)
    # a higher target gives a smaller adapted step, so more leapfrog steps per draw
    assert sum(hi["chains"][0]["n_steps"]) > sum(lo["chains"][0]["n_steps"])


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_transformed_value_without_static_shape():
    """HalfStudentT(dims=...) has a log value var of type shape (None,) even with frozen dims;
    its shape comes from the initial point (the horseshoe regression in pymc_overview)."""
    sys.path.insert(0, str(ROOT / "bench" / "posteriordb"))
    import sweep
    from pymc.model.transform.optimization import freeze_dims_and_data
    from pytensor_mojo.ndlinker import compile_model_capi, value_shapes
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    with pm.Model(coords={"p": ["a", "b", "c"]}) as m:
        lam = pm.HalfStudentT("lam", 5, dims="p")
        z = pm.Normal("z", 0.0, 1.0, dims="p")
        s = pm.HalfNormal("s", 2.0)
        pm.Normal("y", pm.math.dot(X, z * lam), s, observed=y)
    fm = freeze_dims_and_data(m)
    assert any(None in v.type.shape for v in fm.value_vars)
    shapes = dict(zip([v.name for v in fm.value_vars], value_shapes(fm)))
    assert shapes == {"lam_log__": (3,), "z": (3,), "s_log__": ()}
    so, data, dim, _ = compile_model_capi(fm, "pm_horseshoe3")
    assert dim == 7
    chk = sweep.check_vs_pymc(fm, so, "pm_horseshoe3", data, dim)
    assert chk["match"] and chk["n_finite"] == 20, chk
    idata = sample(fm, chains=2, tune=200, draws=100, seed=1)
    assert idata["posterior"]["lam"].shape == (2, 100, 3)
    assert (idata["posterior"]["lam"].values > 0).all()
