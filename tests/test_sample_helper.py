"""pytensor_mojo.sample: PyMC model -> generated Mojo -> mojo-nuts -> ArviZ DataTree."""
import pathlib
import sys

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


def test_deterministic_wrapping_a_named_variable_keeps_its_own_name():
    # 15-Social_Networks: pm.Deterministic("std_T", stds) on LKJCholeskyCov's stds. After
    # freeze_dims_and_data the deterministic's output is named "rho_stds", like the variable
    # it wraps, so naming outputs by .name collected both under one key and the reshape broke.
    from pymc.model.transform.optimization import freeze_dims_and_data

    from pytensor_mojo.sample import raw_to_datatree

    with pm.Model() as m:
        pm.Normal("alpha", 0, 1)
        _chol, corr, stds = pm.LKJCholeskyCov("rho", eta=2, n=2, sd_dist=pm.Exponential.dist(1))
        pm.Deterministic("corrcoef_T", corr[0, 1])
        pm.Deterministic("std_T", stds)
    fm = freeze_dims_and_data(m)
    nc, nd, dim = 2, 3, 4
    rng = np.random.default_rng(0)
    raw = {"dim": dim, "sample_seconds": 0.0,
               "chains": [{"draws": rng.normal(size=nd * dim).tolist(), "n_draws": nd,
                            "diverging": [False] * nd, "n_steps": [1] * nd} for _ in range(nc)]}
    post = raw_to_datatree(fm, raw)["posterior"]
    assert set(post.data_vars) == {"alpha", "rho", "rho_corr", "rho_stds", "corrcoef_T", "std_T"}
    assert post["std_T"].shape == (nc, nd, 2) and post["rho_stds"].shape == (nc, nd, 2)
    np.testing.assert_allclose(post["std_T"].values, post["rho_stds"].values)
    assert post["rho_corr"].shape == (nc, nd, 2, 2)


def _normal_model(name="st"):
    y = np.random.default_rng(4).normal(1.0, 2.0, size=100)
    with pm.Model(name=name) as m:
        mu = pm.Normal("mu", np.float64(0), np.float64(10))
        sigma = pm.HalfNormal("sigma", np.float64(5))
        pm.Normal("y", mu, sigma, observed=y)
    return m


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_sample_stats_have_pymc_names_dtypes_and_work_with_arviz():
    from pytensor_mojo.sample import STAT_DTYPES
    m = _normal_model()
    idata = sample(m, chains=2, tune=300, draws=200, seed=5)
    ss = idata["sample_stats"]
    assert set(ss.data_vars) == set(STAT_DTYPES)
    for k, dt in STAT_DTYPES.items():
        assert ss[k].shape == (2, 200), k
        assert ss[k].dtype == np.dtype(dt), (k, ss[k].dtype)
    assert ((ss["acceptance_rate"] >= 0) & (ss["acceptance_rate"] <= 1)).all()
    assert (ss["tree_depth"] >= 1).all() and not ss["reached_max_treedepth"].any()
    assert (ss["step_size"] > 0).all() and np.isfinite(ss["energy"]).all()
    # lp is the model's log density (with Jacobian) at the draw
    post = idata["posterior"]
    logp = m.compile_logp()
    for c, t in ((0, 0), (1, 199), (0, 77)):
        pt = {"st::mu": post["st::mu"].values[c, t],
              "st::sigma_log__": np.log(post["st::sigma"].values[c, t])}
        np.testing.assert_allclose(float(ss["lp"].values[c, t]), logp(pt), rtol=1e-9)
    # ArviZ diagnostics that need the energy
    import arviz_stats as azs
    b = azs.bfmi(idata)
    b = np.asarray(b["energy"] if hasattr(b, "data_vars") else b)
    assert b.shape == (2,) and np.all((b > 0.3) & (b < 3)), b
    import matplotlib
    matplotlib.use("Agg")
    import arviz_plots as azp
    azp.plot_energy(idata, backend="matplotlib")


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_default_settings_unchanged_and_new_options_reach_the_sampler():
    m = _normal_model("opt")
    a = sample(m, chains=2, tune=200, draws=100, seed=9, return_raw=True)
    b = sample(m, chains=2, tune=200, draws=100, seed=9, maxdepth=10, max_energy_error=1000.0,
               mass_matrix="diag", return_raw=True)
    assert [c["draws"] for c in a["chains"]] == [c["draws"] for c in b["chains"]]
    assert a["settings"]["maxdepth"] == 10 and a["settings"]["max_energy_error"] == 1000.0
    assert "use_grad_based_estimate" in a["settings"]["adapt_options"]["mass_matrix_options"]
    lr = sample(m, chains=2, tune=200, draws=100, seed=9, mass_matrix="low_rank", maxdepth=3,
                max_energy_error=500.0, return_raw=True)
    assert "eigval_cutoff" in lr["settings"]["adapt_options"]["mass_matrix_options"]
    assert lr["settings"]["maxdepth"] == 3 and lr["settings"]["max_energy_error"] == 500.0
    assert max(max(c["stats"]["tree_depth"]) for c in lr["chains"]) <= 3
    idata = sample(m, chains=2, tune=300, draws=200, seed=9, mass_matrix="low_rank")
    assert abs(float(idata["posterior"]["opt::mu"].mean()) - 1.0) < 0.8
    for bad in ({"mass_matrix": "dense"}, {"maxdepth": 0}, {"maxdepth": 2.5},
                {"max_energy_error": 0.0}):
        with pytest.raises(ValueError):
            sample(m, chains=1, tune=10, draws=10, **bad)


def _flat_tail_model(k=20, exposure=50.0):
    # Issue #29 in miniature: Gamma(0.01, 0.01) rates with no events. On the log scale each
    # posterior is log Gamma(0.01, 0.01 + exposure): sd sqrt(trigamma(0.01)) ~ 100, a long
    # exponential left tail where the gradient is constant (0.01).
    with pm.Model(name="flattail") as m:
        lam = pm.Gamma("lam", np.float64(0.01), np.float64(0.01), shape=k)
        pm.Poisson("y", np.full(k, exposure) * lam, observed=np.zeros(k, dtype="int64"))
    return m


def _unconstrained(raw):
    return np.stack([np.asarray(c["draws"]).reshape(c["n_draws"], raw["dim"]) for c in raw["chains"]])


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_draw_mass_matrix_samples_flat_exponential_tails():
    import arviz_stats as azs
    from scipy.special import digamma, polygamma
    m = _flat_tail_model()
    # 4 x 2000 draws so the tolerances below hold for any seed, not just this one: over seeds
    # 1-20 (arm64) the pooled sd's error had sd 1.3 here and 1.8 with the default guard (largest
    # +4.4), the mean's 0.9; with 2 x 1000 draws the sd's error had sd 3.1-3.2 (largest +8.6).
    raw = sample(m, chains=4, tune=1000, draws=2000, seed=3, mass_matrix="draw", return_raw=True)
    assert raw["settings"]["adapt_options"]["mass_matrix_options"]["use_grad_based_estimate"] is False
    U = _unconstrained(raw)
    assert min(c["step_size"] for c in raw["chains"]) > 1e-3
    assert max(float(azs.rhat(U[..., j])) for j in range(U.shape[-1])) < 1.1
    assert abs(U.mean() - (digamma(0.01) - np.log(50.01))) < 10      # exact -104.5
    assert abs(U.std() - np.sqrt(polygamma(1, 0.01))) < 15             # exact 100.0


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_guard_off_reaches_the_sampler():
    # The nuts-rs weakness behind #29 (the gradient-based estimate ignores or blows up on a
    # warmup window with a constant tail gradient) is pinned without sampling, on a constructed
    # window, in sampler/tests/guard.rs. Whether a whole run then collapses depends on the seed
    # and on rounding (#64: 3 of seeds 1-10 on arm64; not seed 3 on x86-64), so it is not
    # asserted here; this only checks that turning the guard off reaches the sampler.
    m = _flat_tail_model(k=3)
    raw = sample(m, chains=1, tune=50, draws=10, seed=3, mass_matrix_guard=False, return_raw=True)
    assert raw["settings"]["adapt_options"]["mass_matrix_options"]["use_grad_based_estimate"] is True
    assert raw["mass_matrix_guard"]["threshold"] is None
    assert raw["mass_matrix_guard"]["updates"] == 0


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_default_guarded_diag_samples_flat_exponential_tails():
    # The default guard (#29) notices the blow-up and the chains fall back to the draw-based
    # estimate: same checks and draw counts as for mass_matrix="draw" above.
    import arviz_stats as azs
    from scipy.special import digamma, polygamma
    m = _flat_tail_model()
    raw = sample(m, chains=4, tune=1000, draws=2000, seed=3, return_raw=True)
    g = raw["mass_matrix_guard"]
    assert g["threshold"] == 1e6 and g["fallback_chains"] == 4, g
    U = _unconstrained(raw)
    assert min(c["step_size"] for c in raw["chains"]) > 1e-3
    assert max(float(azs.rhat(U[..., j])) for j in range(U.shape[-1])) < 1.1
    assert abs(U.mean() - (digamma(0.01) - np.log(50.01))) < 10      # exact -104.5
    assert abs(U.std() - np.sqrt(polygamma(1, 0.01))) < 15             # exact 100.0
    idata = sample(m, chains=2, tune=1000, draws=1000, seed=3, compute_convergence_checks=False)
    assert idata["sample_stats"].attrs["mass_matrix_guard_fallback_chains"] == 2


@pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")
def test_guard_is_silent_on_a_normal_model_and_validated():
    m = _normal_model("grd")
    a = sample(m, chains=2, tune=300, draws=100, seed=9, return_raw=True)
    b = sample(m, chains=2, tune=300, draws=100, seed=9, mass_matrix_guard=False, return_raw=True)
    assert a["mass_matrix_guard"]["fallback_chains"] == 0
    assert [c["draws"] for c in a["chains"]] == [c["draws"] for c in b["chains"]]
    for bad in (0.5, "x"):
        with pytest.raises(ValueError):
            sample(m, chains=1, tune=10, draws=10, mass_matrix_guard=bad)


def test_discrete_parameters_are_refused_by_name():
    """A model with an unobserved discrete variable gets a message naming it, not a type error
    from deep inside the compile."""
    import pymc as pm
    with pm.Model() as model:
        z = pm.Bernoulli("z", 0.5)
        pm.Normal("x", 0, 1)
        pm.Normal("obs", z, 1, observed=1.0)
    with pytest.raises(NotImplementedError, match=r"discrete parameters are not supported: z\b"):
        sample(model, draws=10, tune=10)

