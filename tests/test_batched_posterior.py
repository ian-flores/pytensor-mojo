"""Equivalence checks for the fast path from raw unconstrained draws to ArviZ."""

import sys
from pathlib import Path

import numpy as np
import pymc as pm
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pytensor_mojo.sample as sampling  # noqa: E402


def raw(draws):
    return {
        "dim": draws.shape[-1],
        "chains": [
            {"draws": chain.ravel().tolist(), "n_draws": len(chain),
             "diverging": [False] * len(chain), "n_steps": [3] * len(chain)}
            for chain in draws
        ],
        "sample_seconds": 1.25,
    }


@pytest.mark.parametrize("include", [False, True])
def test_batch_transforms_against_pointwise(monkeypatch, include):
    with pm.Model(coords={"group": ["a", "b"]}) as m:
        pm.Normal("matrix", shape=(2, 3))
        pm.HalfNormal("rate")
        pm.Beta("fraction", 2, 2, dims="group")
    u = np.random.default_rng(90).normal(size=(3, 17, 9))
    u[0, :4, 6:] = [[-700., -1000., 1000.], [0., 0., -0.], [701., -1., 1.], [-44., 40., -40.]]
    r = raw(u)
    with monkeypatch.context() as ctx:
        ctx.setattr(sampling, "_batch_posterior", lambda *args: None)
        reference = sampling.raw_to_datatree(m, r, include_transformed=include)
    batch = sampling._batch_posterior

    def required(*args):
        result = batch(*args)
        assert result is not None
        return result

    monkeypatch.setattr(sampling, "_batch_posterior", required)
    got = sampling.raw_to_datatree(m, r, include_transformed=include)
    assert got.attrs == reference.attrs
    assert got["sample_stats"].to_dataset().equals(reference["sample_stats"].to_dataset())
    post, expected = got["posterior"].to_dataset(), reference["posterior"].to_dataset()
    assert list(post.data_vars) == list(expected.data_vars)
    assert post.coords.equals(expected.coords)
    for key in post.data_vars:
        assert post[key].dims == expected[key].dims
        assert post[key].dtype == expected[key].dtype
        np.testing.assert_allclose(post[key], expected[key], rtol=2e-15, atol=0.0)
    if include:
        post["rate_log__"].values.fill(-1)
        np.testing.assert_allclose(post["rate"], np.exp(u[..., 6]))


def test_mixed_direct_values():
    with pm.Model() as m:
        pm.Bernoulli("active", 0.5)
        pm.Normal("weight", shape=2)
    draws = np.array([[[1., 2., 3.], [0., -2., -3.]]])
    post = sampling.raw_to_datatree(m, raw(draws))["posterior"]
    assert post["active"].dtype == np.int64
    np.testing.assert_array_equal(post["active"], draws[..., 0])
    np.testing.assert_array_equal(post["weight"], draws[..., 1:])


def test_coupled_transforms_and_deterministics_fall_back(monkeypatch):
    with pm.Model() as m:
        weights = pm.Dirichlet("weights", np.ones(3))
        pm.Deterministic("ratio", weights[1] / weights[2])
    batch = sampling._batch_posterior

    def fallback(*args):
        assert batch(*args) is None

    monkeypatch.setattr(sampling, "_batch_posterior", fallback)
    post = sampling.raw_to_datatree(m, raw(np.zeros((2, 4, 2))))["posterior"]
    np.testing.assert_allclose(post["weights"], 1 / 3)
    np.testing.assert_allclose(post["ratio"], 1.0)
