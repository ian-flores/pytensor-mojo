"""GPU checks (Apple Metal float32; NVIDIA float32 and float64). Skipped when no supported GPU."""
import pathlib, subprocess, sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gpu"))


def _gpu_ok():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr


@pytest.fixture(scope="module")
def gpu():
    ok, out = _gpu_ok()
    if not ok:
        pytest.skip(f"Mojo GPU unavailable: {out[-300:]}")
    return out


def test_vec_add_on_gpu(gpu):
    assert "mismatches: 0 of 1048576" in gpu


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_float32_gpu_eight_schools_close_to_float64_cpu(gpu, scale):
    import run_gpu_check
    r = run_gpu_check.run(20_000, scale=scale, seed=3)
    print(r)
    assert r["finite"]
    assert r["lp_max_rel"] < 1e-5
    assert r["g_max_normrel"] < 1e-5


@pytest.mark.skipif(sys.platform == "darwin", reason="Apple GPUs have no float64")
@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_float64_gpu_eight_schools_matches_float64_cpu(gpu, scale):
    import run_gpu_check
    r = run_gpu_check.run(20_000, scale=scale, seed=3, dtype="float64")
    print(r)
    assert r["finite"]
    assert r["lp_max_rel"] < 1e-9
    assert r["g_max_normrel"] < 1e-9


@pytest.mark.parametrize("dtype,tol", [("float32", 1e-5), ("float64", 1e-9)])
def test_gpu_library_called_repeatedly_matches_cpu(gpu, dtype, tol):
    # The kernel behind a C ABI: one GPU context reused across calls, as a sampler would use it.
    if dtype == "float64" and sys.platform == "darwin":
        pytest.skip("Apple GPUs have no float64")
    import numpy as np
    import run_gpu_check
    n = 5000
    batch = run_gpu_check.GpuBatch(n, dtype)
    try:
        for seed in (0, 1, 2):
            Q = np.random.default_rng(seed).normal(size=(n, run_gpu_check.D)).astype(dtype)
            lp, g = batch.eval(Q)
            L, G, _ = run_gpu_check.cpu_ref(Q.astype(np.float64))
            assert np.max(np.abs(lp - L) / np.abs(L)) < tol
            assert np.max(np.abs(g - G)) / np.max(np.abs(G)) < tol
    finally:
        batch.close()


# Posterior of eight schools (non-centered) in the unconstrained space [mu, log tau, theta_tilde x 8],
# from nutpie: 4 chains x 20,000 draws, target_accept 0.9.
ES8_REF_MEAN = [4.398, 0.810, 0.315, 0.096, -0.089, 0.065, -0.157, -0.069, 0.363, 0.076]
ES8_REF_SD = [3.314, 1.159, 0.993, 0.932, 0.962, 0.947, 0.934, 0.948, 0.964, 0.972]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_many_chain_hmc_on_gpu_matches_reference_posterior(gpu, dtype):
    # 4096 chains, every one a GPU thread; chain states never leave the GPU between steps.
    if dtype == "float64" and sys.platform == "darwin":
        pytest.skip("Apple GPUs have no float64")
    import numpy as np
    import many_chain_hmc
    x, info = many_chain_hmc.sample(chains=4096, warmup=300, draws=200, seed=1, dtype=dtype)
    print(info)
    flat = x.reshape(-1, x.shape[-1]).astype(np.float64)
    assert np.isfinite(flat).all()
    ref_mean, ref_sd = np.array(ES8_REF_MEAN), np.array(ES8_REF_SD)
    assert np.max(np.abs(flat.mean(0) - ref_mean) / ref_sd) < 0.03
    assert np.max(np.abs(flat.std(0) / ref_sd - 1)) < 0.03
    assert 0.6 < info["last_accept"] < 0.95


@pytest.mark.parametrize("dtype,tol", [("float32", 5e-6), ("float64", 1e-11)])
def test_data_parallel_poisson_on_gpu_matches_cpu_kernel(gpu, dtype, tol):
    # One evaluation spread over the GPU, data on the device, against the generated CPU kernel.
    if dtype == "float64" and sys.platform == "darwin":
        pytest.skip("Apple GPUs have no float64")
    import data_parallel_check
    r = data_parallel_check.run(20_000, dtype)
    print(r)
    assert r["lp_rel_err"] < tol
    assert r["grad_rel_err"] < tol


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nuts_with_gpu_evaluations_matches_cpu_posterior(gpu, dtype):
    # mojo-nuts sampling a library whose logp + gradient run on the GPU (the sampler ABI's
    # `_gpu_init` path), against the generated CPU kernel for the same model.
    if dtype == "float64" and sys.platform == "darwin":
        pytest.skip("Apple GPUs have no float64")
    import sample_on_gpu
    from nuts_bench.runners import BIN
    if not BIN.exists():
        pytest.skip("build sampler: pixi run build-sampler")
    r = sample_on_gpu.run(5000, dtype, chains=2, tune=300, draws=500, seed=1)
    print(r)
    assert r["gpu_divergences"] == 0
    assert r["mean_diff_in_sd"] < 0.2      # two independent 1000-draw runs
    assert r["sd_ratio_off"] < 0.2
