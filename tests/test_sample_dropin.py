"""pytensor_mojo.sample as a drop-in for pm.sample (issue #30): arguments, output layout, warnings."""
import logging
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pymc as pm
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo import sample as sample_mod  # noqa: E402
from pytensor_mojo.sample import find_sampler, sample  # noqa: E402

try:
    find_sampler()
    HAVE = True
except FileNotFoundError:
    HAVE = False
needs_sampler = pytest.mark.skipif(not HAVE, reason="build sampler: pixi run build-sampler")


def _grouped_model():
    """Varying intercepts with pm.Data, coords on every axis and a deterministic with dims."""
    rng = np.random.default_rng(0)
    idx = np.repeat(np.arange(3), 10)
    with pm.Model(coords={"group": ["a", "b", "c"], "obs": np.arange(30)}) as m:
        x = pm.Data("x", rng.normal(size=30), dims="obs")
        g = pm.Data("g", idx, dims="obs")
        mu = pm.Normal("mu", 0.0, 5.0, dims="group")
        s = pm.HalfNormal("s", 2.0)
        b = pm.Normal("b", 0.0, 1.0)
        pm.Deterministic("mu2", mu * 2, dims="group")
        pm.Normal("y", mu[g] + b * x, s, observed=rng.normal(size=30) + idx, dims="obs")
    return m


def _matrix_model():
    """2-D dims, a named (prefixed) model and a positive vector; no pm.Data."""
    rng = np.random.default_rng(1)
    coords = {"school": ["s1", "s2", "s3", "s4"], "subject": ["math", "art"]}
    y = rng.normal(size=(4, 2))
    with pm.Model(coords=coords, name="mx") as m:
        tau = pm.HalfNormal("tau", 1.0, dims="subject")
        theta = pm.Normal("theta", 0.0, tau, dims=("school", "subject"))
        pm.Deterministic("theta_mean", theta.mean(0), dims="subject")
        pm.Normal("y", theta, 1.0, observed=y, dims=("school", "subject"))
    return m


def _assert_same_layout(ours, ref):
    assert set(ours.children) == set(ref.children), (set(ours.children), set(ref.children))
    for g in ours.children:
        a, b = ours[g].to_dataset(), ref[g].to_dataset()
        if g == "sample_stats":
            # pm.sample adds PyMC-only stats (largest_eigval, perf_counter_*, ...)
            assert set(a.data_vars) <= set(b.data_vars), set(a.data_vars) - set(b.data_vars)
        else:
            assert set(a.data_vars) == set(b.data_vars), (g, set(a.data_vars), set(b.data_vars))
        for v in a.data_vars:
            assert a[v].dims == b[v].dims, (g, v, a[v].dims, b[v].dims)
            assert a[v].shape == b[v].shape, (g, v)
            if g != "sample_stats" or v != "n_steps":        # n_steps: int64 here, float64 in PyMC
                assert a[v].dtype == b[v].dtype, (g, v, a[v].dtype, b[v].dtype)
        for c in a.coords:
            np.testing.assert_array_equal(a[c].values, b[c].values)
        if g in ("observed_data", "constant_data"):
            for v in a.data_vars:
                np.testing.assert_array_equal(a[v].values, b[v].values)
    for g in ("posterior", "sample_stats"):
        assert {"sampling_time", "tuning_steps"} <= set(ours[g].attrs)
        assert ours[g].attrs["tuning_steps"] == ref[g].attrs["tuning_steps"]


@needs_sampler
@pytest.mark.parametrize("make", [_grouped_model, _matrix_model])
def test_output_layout_matches_pm_sample(make):
    m = make()
    kw = {"draws": 60, "tune": 80, "chains": 2, "random_seed": 4, "progressbar": False,
              "idata_kwargs": {"log_likelihood": True, "include_transformed": True}}
    with m, warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)     # pm.sample: log_likelihood deprecation
        ref = pm.sample(nuts_sampler="pymc", **kw)
        ours = sample(**kw)
    _assert_same_layout(ours, ref)
    # and without idata_kwargs: no log_likelihood group, no unconstrained values
    with m:
        ref = pm.sample(draws=60, tune=80, chains=2, random_seed=4, progressbar=False,
                        nuts_sampler="pymc", compute_convergence_checks=False)
    ours = sample(m, draws=60, tune=80, chains=2, random_seed=4, compute_convergence_checks=False)
    _assert_same_layout(ours, ref)
    assert "log_likelihood" not in ours.children


@needs_sampler
def test_grouped_model_posterior_is_right():
    m = _grouped_model()
    idata = sample(m, draws=300, tune=300, chains=2, random_seed=2)
    mu = idata["posterior"]["mu"].mean(("chain", "draw"))
    # observed y = noise + group index, so the group means are near 0, 1, 2
    np.testing.assert_allclose(mu.sel(group=["a", "b", "c"]).values, [0, 1, 2], atol=0.8)
    np.testing.assert_allclose(idata["posterior"]["mu2"].values, 2 * idata["posterior"]["mu"].values)
    # constant_data / observed_data come from the original model, not the frozen copy
    np.testing.assert_array_equal(idata["constant_data"]["g"].values, np.repeat(np.arange(3), 10))


class _Capture:
    """Wrap subprocess.run to record mojo-nuts command lines and --init vectors."""

    def __init__(self, monkeypatch):
        self.cmds, self.inits = [], []
        real = subprocess.run

        def run(cmd, *a, **k):
            if "--lib" not in cmd:                        # the Mojo compiler, not mojo-nuts
                return real(cmd, *a, **k)
            self.cmds.append(list(cmd))
            if "--init" in cmd:
                self.inits.append(np.fromfile(cmd[cmd.index("--init") + 1], dtype="<f8"))
            return real(cmd, *a, **k)
        monkeypatch.setattr(sample_mod.subprocess, "run", run)

    def flags(self, i=-1):
        c = self.cmds[i]
        return {c[j]: c[j + 1] for j in range(1, len(c), 2) if c[j] not in ("--lib", "--data", "--out", "--init")}


def _small_model(name="dd"):
    y = np.random.default_rng(4).normal(1.0, 2.0, size=100)
    with pm.Model(name=name) as m:
        mu = pm.Normal("mu", np.float64(0), np.float64(10))
        sigma = pm.HalfNormal("sigma", np.float64(5))
        pm.Normal("y", mu, sigma, observed=y)
    return m


@needs_sampler
def test_defaults_unchanged_for_existing_callers(monkeypatch):
    cap = _Capture(monkeypatch)
    m = _small_model()
    a = sample(m, chains=2, tune=200, draws=100, return_raw=True)
    b = sample(m, chains=2, tune=200, draws=100, seed=1, return_raw=True)
    c = sample(m, chains=2, tune=200, draws=100, random_seed=1, return_raw=True)
    d = sample(m, chains=2, tune=200, draws=100, seed=1, target_accept=0.8, init="jitter+adapt_diag",
               return_raw=True)
    draws = [[ch["draws"] for ch in r["chains"]] for r in (a, b, c, d)]
    assert draws[0] == draws[1] == draws[2] == draws[3]
    # exactly the command line the previous sample() built: no new flags by default
    assert cap.flags(0) == {"--model": "pm_dd", "--chains": "2", "--tune": "200", "--draws": "100",
                            "--seed": "1", "--cores": "2", "--target-accept": "0.8", "--init-jitter": "1"}
    assert all(cap.flags(i) == cap.flags(0) for i in range(4))
    np.testing.assert_array_equal(cap.inits[0], sample_mod.initial_point(m))
    # seed and random_seed are the same thing
    e = sample(m, chains=2, tune=200, draws=100, seed=7, return_raw=True)
    f = sample(m, chains=2, tune=200, draws=100, random_seed=7, return_raw=True)
    assert [ch["draws"] for ch in e["chains"]] == [ch["draws"] for ch in f["chains"]] != draws[0]


@needs_sampler
def test_random_seed_forms(monkeypatch):
    cap = _Capture(monkeypatch)
    m = _small_model("rs")
    kw = {"chains": 1, "tune": 50, "draws": 20, "return_raw": True}
    sample(m, random_seed=np.random.default_rng(5), **kw)
    sample(m, random_seed=np.random.default_rng(5), **kw)
    sample(m, random_seed=[1, 2], **kw)
    sample(m, random_seed=None, **kw)
    sample(m, random_seed=None, **kw)
    seeds = [int(cap.flags(i)["--seed"]) for i in range(5)]
    assert seeds[0] == seeds[1] and seeds[3] != seeds[4]
    assert all(0 <= s < 2**62 for s in seeds)
    idata = sample(m, chains=1, tune=50, draws=20, random_seed=None)
    assert idata.attrs["random_seed"] == int(cap.flags()["--seed"])
    with pytest.raises(ValueError, match="not both"):
        sample(m, random_seed=1, seed=1, **kw)
    with pytest.raises(ValueError, match=">= 0"):
        sample(m, random_seed=-1, **kw)
    with pytest.raises(TypeError, match="RandomState"):
        sample(m, random_seed=np.random.RandomState(1), **kw)


@needs_sampler
def test_initvals_var_names_and_positional_draws(monkeypatch):
    cap = _Capture(monkeypatch)
    m = _grouped_model()
    with m:
        idata = sample(40, tune=60, chains=2, init="adapt_diag",
                       initvals={"mu": np.array([1.0, 2.0, 3.0]), "s": 2.0}, var_names=["mu", "mu2"])
    assert set(idata["posterior"].data_vars) == {"mu", "mu2"}
    assert idata["posterior"]["mu"].shape == (2, 40, 3)
    names = [v.name for v in pm.model.transform.optimization.freeze_dims_and_data(m).value_vars]
    assert names == ["mu", "s_log__", "b"]
    np.testing.assert_allclose(cap.inits[-1], [1.0, 2.0, 3.0, np.log(2.0), 0.0])
    # include_transformed keeps the value variable of a selected transformed variable
    idata = sample(m, draws=20, tune=40, chains=1, var_names=["s"],
                   idata_kwargs={"include_transformed": True}, compute_convergence_checks=False)
    assert set(idata["posterior"].data_vars) == {"s", "s_log__"}
    with pytest.raises(ValueError, match="not in the model"):
        sample(m, draws=10, tune=10, chains=1, var_names=["nope"])
    with pytest.raises(ValueError, match="uniform"):
        sample(m, draws=10, tune=10, chains=1, initvals={"s": 1.0}, init="uniform")


@needs_sampler
@pytest.mark.parametrize("init,mass", [("adapt_diag", "diag"), ("jitter+adapt_diag", "draw")])
def test_per_chain_initvals_follow_chain_id(monkeypatch, init, mass):
    cap = _Capture(monkeypatch)
    m = _grouped_model()
    first = {"s": 0.5, "mu": [1.0, -1.0, 2.0]}
    last = {"b": 2.0, "s": 3.0}
    starts = [first, None, last]
    kw = {"chains": 3, "tune": 60, "draws": 30, "return_raw": True,
          "random_seed": 421, "init": init, "mass_matrix": mass}
    serial = sample(m, cores=1, initvals=starts, **kw)
    assert "--init-per-chain" in cap.cmds[0]
    np.testing.assert_allclose(cap.inits[0].reshape(3, 5), [
        [1.0, -1.0, 2.0, np.log(0.5), 0.0],
        [0.0, 0.0, 0.0, np.log(2.0), 0.0],
        [0.0, 0.0, 0.0, np.log(3.0), 2.0],
    ])
    parallel = sample(m, cores=2, initvals=tuple(starts), **kw)
    assert serial["chains"] == parallel["chains"]
    # Keep the same chain IDs and RNG streams, and vary only the shared start.
    for i, start in enumerate(starts):
        shared = sample(m, initvals=start, **kw)
        assert "--init-per-chain" not in cap.cmds[-1]
        assert serial["chains"][i] == shared["chains"][i]
        assert serial["chains"][(i + 1) % 3]["draws"] != shared["chains"][(i + 1) % 3]["draws"]
    with pytest.raises(ValueError, match=r"initvals\[1\].*not finite"):
        sample(m, initvals=[None, {"b": np.nan}, None], **kw)


@pytest.mark.parametrize("starts,options,error,match", [
    ([None], {}, ValueError, "2 entries"),
    ([{}, {}, {}], {}, ValueError, "2 entries"),
    ([{}, 0], {}, TypeError, r"initvals\[1\]"),
    ([{}, None], {"init": "uniform"}, ValueError, "uniform"),
    ([{}, None], {"mass_matrix": "low_rank"}, ValueError, "low_rank"),
    ([{}, None], {"discrete": "gibbs"}, ValueError, "Gibbs"),
])
def test_per_chain_initvals_errors(starts, options, error, match):
    with pytest.raises(error, match=match):
        sample(_small_model(), chains=2, initvals=starts, **options)


@needs_sampler
def test_per_chain_cli_rejects_invalid_buffers(tmp_path):
    lib, data, dim, _ = sample_mod.compile_model_capi(_small_model(), "pm_dd")
    data_path = tmp_path / "data.f64"
    np.asarray(data, dtype="<f8").tofile(data_path)
    cmd = [str(find_sampler()), "--lib", str(lib), "--model", "pm_dd",
           "--data", str(data_path), "--chains", "2", "--init-per-chain"]
    start = tmp_path / "init.f64"
    for extra, message in [([], "requires --init"), (["--gibbs"], "without Gibbs"),
                           (["--mass-matrix", "low-rank"], "diagonal NUTS")]:
        r = subprocess.run(cmd + extra, check=False, capture_output=True, text=True)
        assert r.returncode and message in r.stderr
    for length, message in [(dim * 8, "expected 2 point"), (2 * dim * 8 + 1, "partial float64")]:
        start.write_bytes(bytes(length))
        r = subprocess.run(cmd + ["--init", str(start)], check=False, capture_output=True, text=True)
        assert r.returncode and message in r.stderr


@needs_sampler
def test_convergence_warnings_like_pm_sample(caplog):
    m = _small_model("cw")
    # a tiny max_energy_error makes most trajectories count as divergent
    with caplog.at_level(logging.INFO, logger="pymc"):
        sample(m, chains=2, tune=100, draws=100, max_energy_error=0.01)
    msgs = [r.getMessage() for r in caplog.records if r.name.startswith("pymc")]
    assert any("divergences after tuning" in s for s in msgs), msgs
    assert any("at least 4 chains" in s for s in msgs), msgs
    for quiet_kw in ({"quiet": True}, {"compute_convergence_checks": False}):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="pymc"):
            sample(m, chains=2, tune=100, draws=100, max_energy_error=0.01, **quiet_kw)
        assert not [r for r in caplog.records if r.name.startswith("pymc.stats")], quiet_kw


@needs_sampler
def test_nuts_options_ignored_and_rejected_arguments():
    m = _small_model("na")
    kw = {"chains": 1, "tune": 30, "draws": 10, "return_raw": True}
    ta = lambda r: r["settings"]["adapt_options"]["step_size_settings"]["target_accept"]  # noqa: E731
    assert ta(sample(m, nuts={"target_accept": 0.9}, **kw)) == 0.9
    assert ta(sample(m, nuts_sampler_kwargs={"target_accept": 0.7}, **kw)) == 0.7
    r = sample(m, nuts={"max_treedepth": 4}, nuts_sampler="mojo", init="auto", **kw)
    assert r["settings"]["maxdepth"] == 4
    assert sample(m, max_treedepth=5, **kw)["settings"]["maxdepth"] == 5
    with pytest.warns(UserWarning, match="step_scale"):
        sample(m, nuts={"step_scale": 0.3}, **kw)
    for k, v in {"n_init": 10, "jitter_max_retries": 3, "mp_ctx": "spawn", "blas_cores": 2, "backend": "numba",
                     "compile_kwargs": {}, "keep_warning_stat": True, "progressbar_theme": "x"}.items():
        with pytest.warns(UserWarning, match=f"`{k}` is ignored"):
            sample(m, **kw, **{k: v})
    with pytest.warns(UserWarning, match="`step` argument is ignored"):
        sample(m, step=object(), **kw)
    with pytest.warns(UserWarning, match="idata_kwargs"):
        sample(m, chains=1, tune=30, draws=10, idata_kwargs={"save_warmup": True},
               compute_convergence_checks=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                    # pm.sample's defaults warn about nothing
        sample(m, progressbar=False, quiet=True, n_init=200_000, blas_cores="auto", **kw)
    bad = [(ValueError, {"target_accept": 0.8, "nuts": {"target_accept": 0.9}}),
           (ValueError, {"nuts": {}, "nuts_sampler_kwargs": {}}),
           (ValueError, {"return_inferencedata": False}),
           (ValueError, {"discard_tuned_samples": False}),
           (ValueError, {"callback": lambda *a: None}),
           (ValueError, {"trace": object()}),
           (ValueError, {"nuts_sampler": "nutpie"}),
           (ValueError, {"init": "advi"}),
           (ValueError, {"target_accept": 1.5}),
           (TypeError, {"not_an_argument": 1})]
    for exc, b in bad:
        with pytest.raises(exc):
            sample(m, **kw, **b)


def test_pymc_has_no_nuts_sampler_hook():
    """pm.sample dispatches nuts_sampler on fixed names: if this starts passing, revisit #30."""
    with _small_model("hk"), pytest.raises(ValueError, match="Sampler mojo not found"):
        pm.sample(nuts_sampler="mojo", draws=10, tune=10, chains=1, progressbar=False)


@needs_sampler
def test_chains_none_uses_available_cores(monkeypatch):
    """An unspecified core count needs the host CPU count to resolve chains=None."""
    import os

    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    with pm.Model() as model:
        pm.Normal("x")
    fit = sample(model, chains=None, draws=10, tune=50, random_seed=13, compute_convergence_checks=False)
    assert fit.posterior["x"].shape == (3, 10)
