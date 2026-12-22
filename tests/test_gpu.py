"""GPU checks (Apple Metal float32; NVIDIA float32 and float64). Skipped when no supported GPU."""
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gpu"))


def _gpu_ok():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], check=False, capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr


@pytest.fixture(scope="module")
def gpu():
    ok, out = _gpu_ok()
    if not ok:
        pytest.skip(f"Mojo GPU unavailable: {out[-300:]}")
    return out


def test_vec_add_on_gpu(gpu):
    assert "mismatches: 0 of 1048576" in gpu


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
