"""Finite latent variables, both sides of issue #107."""
from __future__ import annotations

import ctypes
import pathlib
import subprocess
import sys

import numpy as np
import pymc as pm
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench.discrete import MODELS, compound, model_for
from nuts_bench.runners import assert_posteriors_agree, summarize
from pytensor_mojo.discrete import compile_mixed
from pytensor_mojo.ndcodegen import missing_ops
from pytensor_mojo.ndlinker import CapiModel, _Capture, compile_model_capi, frozen
from pytensor_mojo.sample import STAT_DTYPES, find_sampler, initial_point, sample


def _check_kernel(model, *, mixed):
    model = frozen(model)
    ip = model.initial_point()
    logp = model.compile_logp()
    grad = model.compile_dlogp()
    if mixed:
        so, data, dim, layout = compile_mixed(model, "pm_model")
        x = layout.set_start(data, initial_point(model))
    else:
        so, data, dim, _ = compile_model_capi(model, "pm_model")
        assert missing_ops(_Capture.sink[-1]) == ([], [])
        x = initial_point(model)
    kernel = CapiModel(so, "pm_model", data)
    rng = np.random.default_rng(107)
    for _ in range(20):
        v = x + rng.normal(size=dim)
        point = {**ip, model.continuous_value_vars[0].name: v[0]}
        rc, lp, g = kernel(v)
        assert rc == 0
        np.testing.assert_allclose(lp, logp(point), rtol=1e-10)
        np.testing.assert_allclose(g, grad(point), rtol=1e-10)
        if not mixed:
            continue
        score = kernel.lib.pm_model_gibbs
        ptr = ctypes.c_void_p
        score.argtypes = [ptr, ptr, ctypes.c_size_t, ptr]
        lo, count = layout.bounds[0]
        for i in range(ip["z"].size):
            scores = np.empty(count)
            assert score(data.ctypes.data, v.ctypes.data, i, scores.ctypes.data) == 0
            expected = []
            for val in range(lo, lo + count):
                z = ip["z"].copy()
                z.flat[i] = val
                expected.append(logp({**point, "z": z}))
            # Only dependent terms are evaluated; compare log odds.
            ref = int(ip["z"].flat[i]) - lo
            np.testing.assert_allclose(scores - scores[ref], np.subtract(expected, expected[ref]),
                                       rtol=1e-10, atol=1e-12)
        assert kernel(v)[1] == lp  # scoring must not mutate z


def _summary(trace, kind):
    data = {}
    for name, var in trace.posterior.data_vars.items():
        a = var.values
        if kind == "occupancy" and name == "z":
            assert (a[..., 1] == 1).all()  # detected, hence necessarily occupied
            a = a[..., [0, 2]]
        data[name] = a
    return summarize(data)


def _compare(kind, left, right):
    def draws(seed):
        kwargs = {"chains": 2, "cores": 1, "tune": 600, "draws": 2000,
                  "compute_convergence_checks": False, "progressbar": False}
        return (_summary(left(random_seed=seed, **kwargs), kind),
                _summary(right(random_seed=seed + 1, **kwargs), kind))

    a, b = assert_posteriors_agree(draws, seed=107, label=kind)
    assert set(a) == set(b)
    for s in (a, b):
        assert all(v["ess_bulk"] > 100 and v["rhat"] < 1.06 for v in s.values()), s


@pytest.mark.parametrize("kind", MODELS)
def test_mixed(kind):
    m = model_for(kind)
    _check_kernel(m, mixed=True)
    _compare(kind, lambda **kw: sample(m, discrete="gibbs", **kw), lambda **kw: compound(m, **kw))


@pytest.mark.parametrize("kind", MODELS)
def test_marginalized(kind):
    marginal = pytest.importorskip("pymc_extras.marginal", reason="pixi run -e gallery pytest")
    model = model_for(kind)
    m = marginal.marginalize(model, ["z"])
    _check_kernel(m, mixed=False)

    def recovered(sampler, **kw):
        fit = sampler(model=m, **kw)
        marginal.recover(fit, model=m, random_seed=kw["random_seed"] + 123)
        return fit

    _compare(kind, lambda **kw: recovered(sample, **kw), lambda **kw: recovered(pm.sample, **kw))
    _compare(kind, lambda **kw: recovered(sample, **kw),
             lambda **kw: recovered(pm.sample, nuts_sampler="nutpie", **kw))
    _compare(kind, lambda **kw: sample(model, discrete="gibbs", **kw),
             lambda **kw: recovered(sample, **kw))


def test_gibbs_reproducible_and_ordered():
    with pm.Model() as m:
        a = pm.Bernoulli("a", 0.5)
        mu = pm.Normal("mu")
        b = pm.Binomial("b", n=3, p=0.4)
        pm.Deterministic("sum", a + b)
        pm.Normal("y", mu + a - b, 1, observed=0.8)
    kwargs = {"draws": 300, "tune": 200, "chains": 2, "seed": 34, "discrete": "gibbs",
              "initvals": {"a": 0, "b": 2}, "compute_convergence_checks": False}
    result = sample(m, cores=1, **kwargs)
    again = sample(m, cores=2, **kwargs)
    assert "Gibbs" in result.attrs["sampler"]
    assert result.posterior.to_dataset().equals(again.posterior.to_dataset())
    assert set(result.sample_stats.data_vars) == set(STAT_DTYPES)
    assert np.isfinite(result.sample_stats.lp.values).all()
    assert (result.sample_stats.step_size.std("draw") < 1e-12).all()
    p = result.posterior
    assert set(np.unique(p.a.values)) == {0, 1}
    assert set(np.unique(p.b.values)) == {0, 1, 2, 3}
    assert p.a.dtype == p.b.dtype == np.dtype("int64")
    np.testing.assert_array_equal(p["sum"], p.a + p.b)
    logp = m.compile_logp()
    for i in range(25):
        point = {k: p[k].values[0, i] for k in ("a", "mu", "b")}
        np.testing.assert_allclose(result.sample_stats.lp.values[0, i], logp(point), rtol=1e-10)


def test_gibbs_rejects_unbounded_and_variable_support():
    with pm.Model() as m:
        pm.Poisson("z", 1)
        pm.Normal("mu")
    with pytest.raises(NotImplementedError, match="no finite Gibbs support for z"):
        sample(m, discrete="gibbs")
    with pm.Model() as m:
        a = pm.Bernoulli("a", 0.5)
        pm.Binomial("z", n=a + 2, p=0.4)
        pm.Normal("mu")
    with pytest.raises(NotImplementedError, match="fixed scalar support"):
        sample(m, discrete="gibbs")
    with pytest.raises(NotImplementedError, match="device='cpu'"):
        sample(m, discrete="gibbs", device="gpu")


def test_gibbs_validates_packed_header(tmp_path):
    m = model_for("changepoint")
    so, data, _, layout = compile_mixed(m, "pm_model")
    layout.set_start(data, initial_point(m))
    path = tmp_path / "data.f64"
    cmd = [str(find_sampler()), "--lib", str(so), "--model", "pm_model",
           "--data", str(path), "--gibbs", "--chains", "1", "--tune", "2", "--draws", "3"]
    data.tofile(path)
    subprocess.run(cmd, check=True, capture_output=True)
    for index, value in [(0, 0), (1, 4), (3, 0), (3, 2**62), (4, 42)]:
        bad = data.copy()
        bad.view(np.int64)[index] = value
        bad.tofile(path)
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        assert proc.returncode == 1 and "invalid" in proc.stderr
    data[:-1].tofile(path)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 1 and "invalid Gibbs data" in proc.stderr


def test_gibbs_invalid_start_and_empty_support():
    with pm.Model() as m:
        pm.Normal("mu")
        pm.DiscreteUniform("z", 3, 2)
    with pytest.raises(ValueError, match="nonempty support"):
        compile_mixed(m, "invalid")
    model = model_for("changepoint")
    with pytest.raises(ValueError, match="initial discrete"):
        sample(model, discrete="gibbs", initvals={"z": 6})


def test_finite_count_supports_and_probabilities():
    # Independent priors give exact reference means. The hypergeometric's
    # lowest possible count is 2, so mapping score indices back to z matters.
    with pm.Model() as m:
        pm.Normal("mu")
        pm.BetaBinomial("a", n=4, alpha=2, beta=3)
        pm.HyperGeometric("b", N=10, k=6, n=6)
    fit = sample(m, draws=2000, tune=300, chains=2, discrete="gibbs", seed=72)
    a, b = fit.posterior.a.values, fit.posterior.b.values
    assert set(np.unique(a)) == set(range(5))
    assert set(np.unique(b)) == set(range(2, 7))
    # Independent exact conditional draws, with no continuous parameters
    # entering either count prior. Allow six Monte Carlo standard errors.
    for draws, mean in ((a, 1.6), (b, 3.6)):
        assert abs(draws.mean() - mean) < 6 * draws.std() / np.sqrt(draws.size)
