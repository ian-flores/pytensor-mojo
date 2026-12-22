"""GPU round trips (issue #63): the per-stage profile of the large-data path, its copy options,
and the many-chain path's mass-matrix upload. Skipped when no supported GPU, except the
``float64-cpu_target`` cases of the two result checks: the same kernels and copy options built with
``target="cpu"`` and run on the CPU (tests/conftest.py). They check the generated code (device
reduction, profiled and plain-memory variants), not copies, timing or the device itself."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "gpu")]


@pytest.fixture(scope="module")
def gpu():
    r = subprocess.run(["mojo", "run", str(ROOT / "gpu" / "vec_add.mojo")], check=False, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"Mojo GPU unavailable: {(r.stdout + r.stderr)[-300:]}")


def _dtype():
    return "float32" if sys.platform == "darwin" else "float64"


def _tol(dtype=None):
    return 2e-5 if (dtype or _dtype()) == "float32" else 1e-10


TARGETS = [pytest.param("gpu", id="gpu"), pytest.param("cpu", id="float64-cpu_target")]


def _target_dtype(target):
    return _dtype() if target == "gpu" else "float64"


OPTIONS = {
    "plain": {"device_reduce": False, "host_buffers": False},
    "device_reduce": {"device_reduce": True, "host_buffers": False},
    "host_buffers": {"device_reduce": False},
    "both": {"device_reduce": True},
    "profile": {"profile": True, "device_reduce": True},
}


# poisson: sums only; row_effects: per-row uploads and a stored gradient copied back;
# groups: scatter-adds (kept on the host reduction); centered_groups: arrays stored on the
# device and never copied back
@pytest.mark.parametrize("target", TARGETS, indirect=True)
@pytest.mark.parametrize("opt", list(OPTIONS))
@pytest.mark.parametrize("which", ["poisson", "row_effects", "groups", "gamma_glm_groups", "centered_groups"])
def test_copy_options_match_cpu_kernel(target, which, opt):
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = gcheck.MODELS[which](6000)
    dtype = _target_dtype(target)
    name = f"trt_{which}_{opt}_{dtype}_{target}"
    so, data, dim, info = gc.compile_model_gpu(model, name, dtype, target=target, **OPTIONS[opt])
    kerns = info["gpu_kernels"]
    if OPTIONS[opt]["device_reduce"]:
        # Scatter-adds keep the host reduction. PyTensor 3.4 can fuse the
        # second Gamma loop into the first. Centering requires all three loops.
        expect = {"groups": [False], "centered_groups": [True, True, False]}.get(which, [True] * len(kerns))
        if which == "gamma_glm_groups":
            assert len(kerns) in (1, 2) and kerns[0]["lookups"] == 1
            expect = [False] if len(kerns) == 1 else [False, True]
        assert [bool(k["device_reduce"]) for k in kerns] == expect, kerns
    else:
        assert not any(k["device_reduce"] for k in kerns)
    assert info["options"]["host_buffers"] == OPTIONS[opt].get("host_buffers", True)
    cso, cdata = compile_model_capi(model, f"trc_{which}")[:2]
    cpu, g = CapiModel(cso, f"trc_{which}", cdata), gc.GpuModel(so, name, data, dim)
    try:
        for seed in range(4):
            q = np.random.default_rng(seed).normal(scale=0.3, size=dim)
            rc1, l1, g1 = cpu(q)
            rc2, l2, g2 = g(q)
            assert rc1 == rc2 == 0
            assert abs(l2 - l1) / abs(l1) < _tol(dtype)
            assert np.max(np.abs(g2 - g1)) / np.max(np.abs(g1)) < _tol(dtype)
    finally:
        g.close()


@pytest.mark.parametrize("target", TARGETS, indirect=True)
def test_device_reduction_reports_an_invalid_point(target):
    """A point the model rejects (a NaN parameter fails the row checks, reduced with all()) is
    still reported when the partial results are added on the device."""
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = gcheck.MODELS["poisson"](6000)
    dtype = _target_dtype(target)
    name = f"trt_inv_{dtype}_{target}"
    so, data, dim, info = gc.compile_model_gpu(model, name, dtype, device_reduce=True, target=target)
    assert info["gpu_kernels"][0]["device_reduce"]
    cso, cdata = compile_model_capi(model, "trc_inv")[:2]
    cpu, g = CapiModel(cso, "trc_inv", cdata), gc.GpuModel(so, name, data, dim)
    try:
        q = np.full(dim, 0.1)
        assert cpu(q)[0] == g(q)[0] == 0
        q[1] = np.nan
        assert cpu(q)[0] != 0 and g(q)[0] != 0
        assert g(np.full(dim, 0.1))[0] == 0              # and the next call is fine again
    finally:
        g.close()


def test_profile_times_every_stage(gpu):
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    model = gcheck.MODELS["row_effects"](6000)
    name = f"trt_prof_{_dtype()}"
    so, data, dim, info = gc.compile_model_gpu(model, name, _dtype(), profile=True)
    g = gc.GpuModel(so, name, data, dim)
    try:
        q = np.zeros(dim)
        g(q)
        g.profile(reset=True)
        for _ in range(3):
            assert g(q)[0] == 0
        st, inside = g.profile(reset=True)
        assert st.shape == (len(info["gpu_kernels"]), len(gc.STAGES))
        tot = st.sum(axis=0)
        for s in ("h2d_params", "pack_rows", "h2d_rows", "kernel", "d2h_partials", "d2h_rows"):
            assert tot[gc.STAGES.index(s)] > 0, s
        assert tot[gc.STAGES.index("device_reduce")] == 0
        assert inside >= st.sum() > 0
        assert g.profile(reset=False)[1] == 0          # the reset cleared the counters
        assert g.sync_ns(10) > 0
    finally:
        g.close()
    # a library built without profile=True has no profile
    so, data, dim, _ = gc.compile_model_gpu(model, f"trt_noprof_{_dtype()}", _dtype())
    g = gc.GpuModel(so, f"trt_noprof_{_dtype()}", data, dim)
    try:
        with pytest.raises(RuntimeError, match="profile=True"):
            g.profile()
    finally:
        g.close()


def _chain_run(cm, q0, masses, resend):
    cm.start(q0)
    out = []
    for it, m in enumerate(masses):
        cm.step(0.05, 4, it, 3, m, resend=resend)
        out.append(cm.positions().copy())
    return np.array(out)


@pytest.mark.parametrize("dtype,tol,target", [
    pytest.param("float32", 2e-5, "gpu", id="float32-gpu"),
    pytest.param("float64", 1e-10, "gpu", id="float64-gpu"),
    pytest.param("float64", 1e-10, "cpu", id="float64-cpu_target")], indirect=["target"])
def test_device_reduction_folds_more_partial_sums_than_one_block(target, dtype, tol):
    """200,000 rows give 782 GPU threads: each thread of the reduction adds rows t, t + BLOCK,
    ... (the fold stride), which the loops of the other tests, with fewer threads than BLOCK,
    never reach."""
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = gcheck.MODELS["poisson"](200_000)
    name = f"trt_fold_{dtype}_{target}"
    so, data, dim, info = gc.compile_model_gpu(model, name, dtype, device_reduce=True, target=target)
    k = info["gpu_kernels"][0]
    assert k["device_reduce"] and k["n_threads"] > 2 * gc.BLOCK
    cso, cdata = compile_model_capi(model, "trc_fold")[:2]
    cpu, g = CapiModel(cso, "trc_fold", cdata), gc.GpuModel(so, name, data, dim)
    try:
        for seed in range(3):
            q = np.random.default_rng(seed).normal(scale=0.05, size=dim)
            rc1, l1, g1 = cpu(q)
            rc2, l2, g2 = g(q)
            assert rc1 == rc2 == 0
            assert abs(l2 - l1) / abs(l1) < tol
            assert np.max(np.abs(g2 - g1)) / np.max(np.abs(g1)) < tol
    finally:
        g.close()


def test_device_reduction_by_default_only_for_many_partial_sums(gpu):
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    for n, want in ((6000, False), (200_000, True)):
        _so, _data, _dim, info = gc.compile_model_gpu(gcheck.MODELS["poisson"](n), f"trt_auto_{n}", _dtype())
        k = info["gpu_kernels"][0]
        assert (k["n_threads"] * k["n_partials"] >= gc.DEVICE_REDUCE_MIN) == want
        assert bool(k["device_reduce"]) == want
        assert info["options"]["host_buffers"]


def test_unchanged_mass_matrix_is_not_resent(gpu):
    """Skipping the upload of an unchanged inverse mass matrix gives the same chains, and a
    changed one is still sent."""
    import chains_check

    from pytensor_mojo import gpu_chains as gch
    from pytensor_mojo.sample import initial_point
    model = chains_check.models()["eight_schools"]()
    cm = gch.compile_model_chains(model, "trt_mass", _dtype())
    try:
        D = cm.dim
        q0 = (initial_point(model) + np.random.default_rng(0).uniform(-1, 1, size=(64, D))).astype(cm.dtype)
        masses = [np.ones(D)] * 3 + [np.full(D, 0.5)] * 3 + [np.ones(D)] * 2
        sent = []
        orig = cm._step

        def spy(*a):
            sent.append(a[5] is not None)
            return orig(*a)

        cm._step = spy
        a = _chain_run(cm, q0, masses, resend=False)
        assert sent == [True, False, False, True, False, False, True, False]
        sent.clear()
        b = _chain_run(cm, q0, masses, resend=True)
        assert all(sent)
        np.testing.assert_array_equal(a, b)
        # the second mass matrix took effect: the chains differ from a run that never changes it
        c = _chain_run(cm, q0, [np.ones(D)] * 8, resend=False)
        assert not np.array_equal(a[3:6], c[3:6])
        cm.sync()
        assert cm.accept().shape == (64,)
    finally:
        cm.close()


def test_device_reduction_keeps_the_absolute_logp_error_at_a_million_rows(gpu):
    """NUTS feels absolute noise in the energy. At a million rows the logp is about -2e6, where
    one float32 ulp is 0.125: the device must not add the partial sums into one float32 total.
    The error with the device reduction stays that of the host reduction."""
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    n = 1_000_000
    model = gcheck.MODELS["poisson"](n)
    cso, cdata = compile_model_capi(model, "trc_1m")[:2]
    cpu = CapiModel(cso, "trc_1m", cdata)
    err = {}
    for dred in (False, True):
        name = f"trt_1m_{dred}_{_dtype()}"
        so, data, dim, info = gc.compile_model_gpu(model, name, _dtype(), device_reduce=dred)
        assert bool(info["gpu_kernels"][0]["device_reduce"]) == dred
        g = gc.GpuModel(so, name, data, dim)
        try:
            e = []
            for seed in range(8):
                q = np.random.default_rng(seed).normal(scale=0.05, size=dim)
                rc1, l1, _ = cpu(q)
                rc2, l2, _ = g(q)
                assert rc1 == rc2 == 0 and abs(l1) > 1e6
                e.append(abs(l2 - l1))
            err[dred] = max(e)
        finally:
            g.close()
    # measured on Apple at these points: 0.22 with either reduction (one float32 total on the
    # device gave up to 2.6 times the host-reduction error at sampler-like points)
    bound = 0.4 if _dtype() == "float32" else 1e-6
    assert err[True] < bound, err
    assert err[True] < 1.5 * err[False] + bound / 100, err
