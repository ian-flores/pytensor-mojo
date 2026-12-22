"""GPU code generation (pytensor_mojo.gpucodegen): a model's fused data loop as a GPU kernel,
generated from the PyMC model, against the generated CPU kernel. Skipped when no supported GPU,
except the ``float64-cpu_target`` cases: the same kernels built with ``target="cpu"`` and run on
the CPU (tests/conftest.py), which need only ``mojo``."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
# (dtype, tolerance, target): float64 also on the CPU target, where no float64 GPU is needed
CASES = [pytest.param("float32", 2e-5, "gpu", id="float32-gpu"),
         pytest.param("float64", 1e-10, "gpu", id="float64-gpu"),
         pytest.param("float64", 1e-10, "cpu", id="float64-cpu_target")]


@pytest.fixture(scope="module")
def gpu():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], check=False, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"Mojo GPU unavailable: {(r.stdout + r.stderr)[-300:]}")


def _models():
    import phase4_sampling as p4
    return {"poisson": p4.poisson_glm, "robust": p4.robust_regression}


@pytest.mark.parametrize("dtype,tol,target", CASES, indirect=["target"])
@pytest.mark.parametrize("which", ["poisson", "robust"])
def test_generated_gpu_kernel_matches_cpu_kernel(target, which, dtype, tol):
    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = _models()[which]()
    name = f"tg_{which}_{dtype}_{target}"
    so, data, dim, info = gc.compile_model_gpu(model, name, dtype, target=target)
    assert len(info["gpu_kernels"]) == 1 and info["gpu_kernels"][0]["rows"] >= 5000
    assert info["options"]["target"] == target
    cso, cdata = compile_model_capi(model, f"tc_{which}")[:2]
    cpu, g = CapiModel(cso, f"tc_{which}", cdata), gc.GpuModel(so, name, data, dim)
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


@pytest.mark.parametrize("dtype,tol,target", CASES, indirect=["target"])
@pytest.mark.parametrize("which", ["groups", "groups_poisson", "crossed", "groups_noncentered"])
def test_generated_gpu_kernel_with_group_lookups_matches_cpu_kernel(target, which, dtype, tol):
    """a[idx] and its scatter-add gradient: rows sorted by group, one partial sum per chunk."""
    sys.path.insert(0, str(ROOT / "gpu"))
    import generated_check as gcheck
    r = gcheck.run(which, 20000 if which == "crossed" else 6000, dtype, target)  # 1000 crossed cells need rows
    assert r["lp_err"] < tol and r["grad_err"] < tol
    assert r["gpu_threads"][0] >= (1000 if which == "crossed" else 50)


STORED = ["logistic", "gamma_glm", "beta_binomial", "row_effects", "lookup_2d", "slopes", "mixture",
          "logistic_groups", "row_effects_groups", "gamma_glm_groups", "negative_binomial", "probit", "weibull",
          "ordered_logistic"]


@pytest.mark.parametrize("dtype,tol,target", CASES, indirect=["target"])
@pytest.mark.parametrize("which", STORED)
def test_generated_gpu_kernel_with_stored_arrays_matches_cpu_kernel(target, which, dtype, tol):
    """Loops that store one value per row (kept on the device for the next loop, copied back
    only when host code reads them), read the parameter vector per row, or look up A[i, j]."""
    sys.path.insert(0, str(ROOT / "gpu"))
    import generated_check as gcheck
    r = gcheck.run(which, 6000, dtype, target)
    assert r["lp_err"] < tol and r["grad_err"] < tol


@pytest.mark.parametrize("target", [pytest.param("gpu", id="gpu"), pytest.param("cpu", id="float64-cpu_target")],
                         indirect=True)
def test_stored_arrays_stay_on_the_device_unless_the_host_reads_them(target):
    sys.path.insert(0, str(ROOT / "gpu"))
    import generated_check as gcheck
    dtype = "float32" if sys.platform == "darwin" and target == "gpu" else "float64"
    k = gcheck.compile_both("centered_groups", 6000, dtype, target)["info"]["gpu_kernels"]
    # the first loop sorts rows by group and stores; the second reads them in model order
    assert k[0]["lookups"] == 1 and k[0]["stores"] and not any(k[0]["readback"])
    assert list(k[1]["maps"]) == [0]
    assert k[1]["stores"] and not any(k[1]["readback"])
    assert list(k[2]["maps"]) == [1]
    k = gcheck.compile_both("row_effects_groups", 6000, dtype, target)["info"]["gpu_kernels"]
    # the gradient of the per-row effects is an output: it has to come back
    assert k[0]["uploads"] == 1 and k[0]["readback"] == [True]


def test_group_lookups_with_too_few_rows_per_group_stay_on_cpu(gpu):
    sys.path.insert(0, str(ROOT / "gpu"))
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    with pytest.raises(NotImplementedError, match="rows per GPU thread"):
        gc.compile_model_gpu(gcheck.groups(4000, G=1000), "tg_sparse_groups", "float32")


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


def test_sample_with_device_gpu_matches_cpu(gpu):
    from nuts_bench.runners import BIN
    if not BIN.exists():
        pytest.skip("build sampler: pixi run build-sampler")
    sys.path.insert(0, str(ROOT / "gpu"))
    import generated_check as gcheck

    from pytensor_mojo.sample import sample
    model = gcheck.groups(6000)
    kw = {"chains": 2, "tune": 300, "draws": 400, "random_seed": 3, "compute_convergence_checks": False}
    g = sample(model, device="gpu", **kw)
    c = sample(model, **kw)
    assert g.attrs["device"].startswith("gpu") and c.attrs["device"] == "cpu"
    assert int(g["sample_stats"]["diverging"].sum()) == 0
    for v in ("mu_a", "sd_a", "b", "s", "a"):
        gm, cm = g["posterior"][v].mean(("chain", "draw")).values, c["posterior"][v].mean(("chain", "draw")).values
        sd = c["posterior"][v].std(("chain", "draw")).values
        assert np.max(np.abs(gm - cm) / sd) < 0.25, v
    with pytest.raises(ValueError, match="device must be"):
        sample(model, device="tpu", **kw)
