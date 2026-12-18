"""Multiple datasets share a generated HMC kernel, with one warmup per dataset (#105)."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGETS = [pytest.param("gpu", id="gpu"), pytest.param("cpu", id="float64-cpu_target")]


@pytest.fixture(scope="module")
def gpu():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], capture_output=True, text=True, check=False)
    if r.returncode:
        pytest.skip(f"Mojo GPU unavailable: {(r.stdout + r.stderr)[-300:]}")


def _group_model():
    import pymc as pm
    with pm.Model() as model:
        g = pm.Data("g", np.array([1, 0, 0, 1, 1]))
        y = pm.Data("y", np.arange(5.0))
        # Equal to y in the original model, but fixed for the whole batch.
        fixed = pm.Data("fixed", np.arange(5.0))
        beta = pm.Normal("beta", np.float64(0), np.float64(1), shape=2)
        pm.Normal("obs", beta[g] + fixed, np.float64(1), observed=y)
    return model


@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_dataset_offsets_and_transitions(target):
    """Distinct float data, int indices and tuning. Group boundaries need not align to a block."""
    from pytensor_mojo import gpu_chains as gc
    model = _group_model()
    y = np.arange(15.0).reshape(3, 5) / 4
    g = np.array([[1, 0, 0, 1, 1], [0, 1, 1, 1, 0], [0, 0, 0, 1, 0]])
    cm = gc.compile_model_chains(model, "tmc_batch", target=target, datasets={"y": y, "g": g})
    try:
        tol = 2e-5 if cm.dtype == np.float32 else 1e-10
        with pytest.raises(ValueError, match="equal number"):
            cm.start(np.zeros((5, 2)))
        for n in (25, 7):  # exercise state reallocation
            q = np.random.default_rng(4).normal(0, 0.2, size=(n * 3, 2))
            lp, grad = cm.logp_grad(q)
            for d in range(3):
                sl = slice(d * n, (d + 1) * n)
                residual = y[d] - np.arange(5.0) - q[sl][:, g[d]]
                expected = -0.5 * (7 * np.log(2 * np.pi) + (q[sl] ** 2).sum(1) + (residual ** 2).sum(1))
                expected_grad = residual @ np.eye(2)[g[d]] - q[sl]
                np.testing.assert_allclose(lp[sl], expected, rtol=tol)
                np.testing.assert_allclose(grad[sl], expected_grad, atol=tol)
            # A deliberate instability in just one group must not contaminate its neighbors.
            cm.step([0.1, 20, 0.05], [2, 5, 3], 0, 123, np.ones((3, 2)), count_divergent=True)
            div = cm.divergent().reshape(3, n)
            assert not div[[0, 2]].any() and div[1].all()
            moved = cm.positions()
            assert (moved[:n] != q[:n].astype(cm.dtype)).any()
            np.testing.assert_array_equal(moved[n:2 * n], q[n:2 * n].astype(cm.dtype))
    finally:
        cm.close()
    np.testing.assert_array_equal(model["y"].get_value(), np.arange(5.0))


@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_posterior_against_independent_cpu_nuts(target):
    """Three regressions differing by 100x in posterior variance, one compiled HMC fit."""
    import pymc as pm

    from nuts_bench.runners import BIN, run_mojo
    from pytensor_mojo import gpu_chains as gc
    from pytensor_mojo.ndlinker import compile_model_capi
    if not BIN.exists():
        pytest.skip("build sampler: pixi run build-sampler")
    y = np.random.default_rng(456).normal([[-1], [1.5], [0.2]], 1, size=(3, 32))
    x = np.broadcast_to(np.array([0.5, 2, 5])[:, None], y.shape)
    with pm.Model() as model:
        obs = pm.Data("y", y[0])
        covariate = pm.Data("x", x[0])
        beta = pm.Normal("beta", np.float64(0), np.float64(2))
        pm.Normal("obs", beta * covariate, np.float64(1), observed=obs)
    draws, info = gc.sample_chains(model, chains=128, tune=200, draws=160, name="tmc_batch_reg",
                                   datasets={"x": x, "y": y}, target=target)
    assert draws.shape == (3, 128, 160, 1)
    assert info["datasets"] == 3 and info["chains"] == 128
    assert np.all(np.abs(info["mean_accept"] - 0.8) < 0.1)
    assert info["step_size"].shape == (3,) and np.ptp(info["step_size"]) > 0
    assert info["divergent_per_chain"].shape == (3, 128)
    np.testing.assert_array_equal(info["n_divergent"], info["divergent_per_chain"].sum(1))
    mass = np.asarray(info["inv_mass"])[:, 0]
    np.testing.assert_allclose(mass, 1 / (0.25 + (x ** 2).sum(1)), rtol=0.5)
    for d, group in enumerate(draws):
        pm.set_data({"x": x[d], "y": y[d]}, model=model)
        so, data = compile_model_capi(model, "tmc_batch_ref")[:2]
        ref = run_mojo(so, "tmc_batch_ref", chains=4, draws=3000, tune=500, seed=5 + d, data=data)["draws"]
        assert abs(group.mean() - ref.mean()) < 0.08 * ref.std()
        assert abs(group.std() / ref.std() - 1) < 0.08


def test_bad_datasets_rejected_before_build():
    from pytensor_mojo import gpu_chains as gc
    model = _group_model()
    for datasets, message in [
        ({}, "map pm.Data"),
        ({"unknown": [[1]]}, "mutable pm.Data"),
        ({"y": np.ones((2, 6))}, "needs shape"),
        ({"y": np.ones((0, 5))}, "needs shape"),
        ({"y": np.ones((3, 5)), "g": np.zeros((2, 5), int)}, "same number"),
        ({"g": np.full((2, 5), 0.5)}, "integers"),
        ({"g": np.full((2, 5), 2)}, "indices below"),
        ({"g": np.full((2, 5), -1)}, "indices below"),
    ]:
        with pytest.raises(ValueError, match=message):
            gc.compile_model_chains(model, "tmc_invalid_batch", target="cpu", datasets=datasets)
