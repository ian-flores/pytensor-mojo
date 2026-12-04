"""GPU code generation (pytensor_mojo.gpucodegen): a model's fused data loop as a GPU kernel,
generated from the PyMC model, against the generated CPU kernel. Skipped when no supported GPU."""
import pathlib, subprocess, sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
DTYPES = [("float32", 2e-5), ("float64", 1e-10)]


@pytest.fixture(scope="module")
def gpu():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"Mojo GPU unavailable: {(r.stdout + r.stderr)[-300:]}")


def _models():
    import phase4_sampling as p4
    return {"poisson": p4.poisson_glm, "robust": p4.robust_regression}


@pytest.mark.parametrize("dtype,tol", DTYPES)
@pytest.mark.parametrize("which", ["poisson", "robust"])
def test_generated_gpu_kernel_matches_cpu_kernel(gpu, which, dtype, tol):
    if dtype == "float64" and sys.platform == "darwin":
        pytest.skip("Apple GPUs have no float64")
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = _models()[which]()
    so, data, dim, info = gc.compile_model_gpu(model, f"tg_{which}_{dtype}", dtype)
    assert len(info["gpu_kernels"]) == 1 and info["gpu_kernels"][0]["rows"] >= 5000
    cso, cdata = compile_model_capi(model, f"tc_{which}")[:2]
    cpu, g = CapiModel(cso, f"tc_{which}", cdata), gc.GpuModel(so, f"tg_{which}_{dtype}", data, dim)
    try:
        for seed in range(6):
            q = np.random.default_rng(seed).normal(scale=0.3, size=dim)
            rc1, l1, g1 = cpu(q)
            rc2, l2, g2 = g(q)
            assert rc1 == rc2 == 0
            assert abs(l2 - l1) / abs(l1) < tol
            assert np.max(np.abs(g2 - g1)) / np.max(np.abs(g1)) < tol
    finally:
        g.close()


def test_model_without_a_long_loop_is_refused(gpu):
    import phase4_sampling as p4
    from pytensor_mojo import gpucodegen as gc
    with pytest.raises(NotImplementedError, match="no loop can run on the GPU"):
        gc.compile_model_gpu(p4.beta_binomial(), "tg_betabin", "float32")


def test_nuts_samples_a_generated_gpu_library(gpu):
    from nuts_bench.runners import BIN, run_mojo
    if not BIN.exists():
        pytest.skip("build sampler: pixi run build-sampler")
    import phase4_sampling as p4
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import compile_model_capi
    dtype = "float32" if sys.platform == "darwin" else "float64"
    model = p4.poisson_glm(N=5000)
    so, data, dim, _ = gc.compile_model_gpu(model, f"tgs_{dtype}", dtype)
    g = run_mojo(so, f"tgs_{dtype}", chains=2, tune=300, draws=500, seed=1, data=data)
    cso, cdata = compile_model_capi(model, "tcs")[:2]
    c = run_mojo(cso, "tcs", chains=2, tune=300, draws=500, seed=1, data=cdata)
    G, C = g["draws"].reshape(-1, dim), c["draws"].reshape(-1, dim)
    assert g["divergences"] == 0
    assert np.max(np.abs(G.mean(0) - C.mean(0)) / C.std(0)) < 0.2
    assert np.max(np.abs(G.std(0) / C.std(0) - 1)) < 0.2
