"""The CPU target of the GPU builders (``target="cpu"``, gpucodegen.TARGETS): the generated
kernels built as a loop over the threads on the CPU, for testing kernel logic without a GPU.

What these check: both targets share one copy of every kernel body and differ only in the
wrapper, the launches and the device API; the CPU build needs no GPU code; it never shares a
cache entry with a GPU build and ignores ``PYTENSOR_MOJO_GPU_TARGET``; it refuses kernels a
sequential loop cannot run; and its options (profile, plain host memory) work. The kernels' results
on the CPU target are checked in tests/test_gpu_codegen.py, test_gpu_chains.py and
test_gpu_roundtrip.py (the ``float64-cpu_target`` cases). Needs only ``mojo``."""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "gpu")]

PATHS = ["gpucodegen", "gpu_chains"]
KERNELS = {"gpucodegen": ["_gk0"], "gpu_chains": ["_mc_eval", "_mc_step"]}


def _graph(model):
    import pytensor
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndlinker import QUERY, _Capture, flat_logp_grad
    q, lp, g, dim = flat_logp_grad(model)
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    return _Capture.sink[-1], dim


@pytest.fixture
def stub_build(monkeypatch, tmp_path):
    """``mojo build`` replaced by a stub that records its command and writes a dummy library
    into a private cache: the generated source can be inspected without compiling it."""
    from pytensor_mojo import ndcodegen as nd
    calls, real_run = [], subprocess.run

    class Done:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kw):
        if list(cmd[1:2]) != ["build"]:
            return real_run(cmd, **kw)
        calls.append(list(cmd))
        pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"stub")
        return Done()

    monkeypatch.setattr(nd, "CACHE", tmp_path)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("PYTENSOR_MOJO_GPU_TARGET", raising=False)
    return calls


def _build(path, target, name="tct", dtype="float64", **opts):
    """Build the poisson GLM's library on ``path`` for ``target``: ``(so, source text)``."""
    import phase4_sampling as p4

    from pytensor_mojo import gpu_chains as gch
    from pytensor_mojo import gpucodegen as gc
    fg, dim = _graph(p4.poisson_glm())
    if path == "gpucodegen":
        so, info = gc.build_gpu_library(fg, name, dim, dtype, target=target, **opts)
    else:
        so, info = gch.build_chain_library(fg, name, dim, dtype, target=target)
    return so, pathlib.Path(info["src_path"]).read_text()


def _body(src, kernel):
    m = re.search(rf"@always_inline\ndef {kernel}_body\(.*?\n\n\n", src, flags=re.DOTALL)
    assert m, kernel
    return m.group(0)


@pytest.mark.parametrize("path", PATHS)
def test_one_kernel_body_two_wrappers(stub_build, path):
    """The kernel bodies are the same text for both targets; only the wrapper, the launch and the
    device API differ. The CPU source has no GPU code and the same exported C functions."""
    _, gpu = _build(path, "gpu")
    _, cpu = _build(path, "cpu")
    assert "from max.gpu" in gpu and "enqueue_function[" in gpu
    assert "max.gpu" not in cpu and "enqueue_function" not in cpu
    for k in KERNELS[path]:
        assert _body(gpu, k) == _body(cpu, k)
        assert gpu.count(f"def {k}_body(") == cpu.count(f"def {k}_body(") == 1
        assert f"\ndef {k}(" in gpu and f"def {k}_cpu(" not in gpu
        assert f"def {k}_cpu(" in cpu and f"\ndef {k}(" not in cpu
        assert f"{k}_cpu(" in cpu.split(f"def {k}_cpu(")[1]          # launched as a direct call
    exports = lambda s: re.findall(r"@export\ndef (\w+)\(", s)  # noqa: E731
    assert exports(gpu) == exports(cpu) and exports(cpu)


@pytest.mark.parametrize("path", PATHS)
def test_cpu_target_has_its_own_cache_entry_and_ignores_the_gpu_target(stub_build, monkeypatch, path):
    """A CPU-target library is never found in place of a GPU one (``cpu`` in its file name, a
    different source), and ``PYTENSOR_MOJO_GPU_TARGET`` does not apply to it: no
    ``--target-accelerator``, and the same cache entry with or without the variable."""
    gpu, _ = _build(path, "gpu")
    cpu, _ = _build(path, "cpu")
    assert gpu != cpu and "_cpu_" in cpu.name and "_cpu_" not in gpu.name
    assert len(stub_build) == 2 and "--target-accelerator" not in stub_build[-1]
    monkeypatch.setenv("PYTENSOR_MOJO_GPU_TARGET", "sm_89")
    assert _build(path, "cpu")[0] == cpu and len(stub_build) == 2      # cached: not built again
    sm89, _ = _build(path, "gpu")
    assert sm89 not in (gpu, cpu) and stub_build[-1][-2:] == ["--target-accelerator", "sm_89"]


def test_unknown_target_is_refused(stub_build):
    for path in PATHS:
        with pytest.raises(ValueError, match="target must be one of"):
            _build(path, "metal")
    assert not stub_build


# --- the guard: what a sequential loop over the threads cannot run -------------------------------

NOT_SEQUENTIAL = {
    "barrier": "    barrier()",
    "shared memory": "    var s = stack_allocation[256, Float32, address_space=AddressSpace.SHARED]()",
    "atomic": "    _ = Atomic.fetch_add(gres, Float64(1))",
    "warp": "    var s = warp.sum(g_s)",
    "thread index": "    var t = Int(thread_idx.x)",
}


@pytest.mark.parametrize("construct", list(NOT_SEQUENTIAL))
def test_cpu_target_refuses_a_kernel_a_loop_cannot_run(construct):
    from pytensor_mojo import gpucodegen as gc
    body = ["    var g_t = g_bx * g_bd + g_tx", NOT_SEQUENTIAL[construct], "    gres[unsafe_offset=g_t] = 1"]
    params = ["gres: Pointer[Float64, MutAnyOrigin]"]
    assert "def _gk9_body(" in gc.kernel_source("_gk9", params, body, "gpu")   # the GPU runs it as written
    with pytest.raises(NotImplementedError, match="CPU target: kernel _gk9 uses"):
        gc.kernel_source("_gk9", params, body, "cpu")
    # a comment that mentions one is not a use
    assert gc.kernel_source("_gk9", params, body[:1] + ["    # no barrier or shared memory here"], "cpu")


@pytest.mark.parametrize("path", PATHS)
def test_cpu_target_refuses_before_building(stub_build, monkeypatch, path):
    """End to end: a device function or a kernel body with a barrier is refused for the CPU
    target, before anything is built; the GPU target builds it."""
    from pytensor_mojo import gpu_chains as gch
    from pytensor_mojo import gpu_math
    src = gpu_math.source
    monkeypatch.setattr(gpu_math, "source", lambda dtype: src(dtype) + "\n\ndef g_sync():\n    barrier()\n")
    with pytest.raises(NotImplementedError, match="CPU target: gpu_math uses 'barrier'"):
        _build(path, "cpu")
    assert not stub_build
    monkeypatch.setattr(gpu_math, "source", src)
    if path == "gpu_chains":
        monkeypatch.setattr(gch, "_MC_STEP_BODY", gch._MC_STEP_BODY + "    barrier()\n")
        with pytest.raises(NotImplementedError, match="CPU target: kernel _mc_step uses 'barrier'"):
            _build(path, "cpu")
        assert not stub_build
    _build(path, "gpu")
    assert len(stub_build) == 1


# --- built and run on the CPU ------------------------------------------------------------------

def test_cpu_target_profile_and_plain_host_memory():
    """``profile=True`` and ``host_buffers=False`` work on the CPU target: results match the CPU
    kernel and every stage the CPU target has is timed. The times say nothing about a GPU."""
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = gcheck.MODELS["row_effects"](6000)
    name = "tct_prof"
    so, data, dim, info = gc.compile_model_gpu(model, name, "float64", target="cpu", profile=True,
                                               host_buffers=False, device_reduce=True)
    assert info["options"] == {"profile": True, "device_reduce": True, "host_buffers": False, "target": "cpu"}
    cso, cdata = compile_model_capi(model, "tct_prof_c")[:2]
    cpu, g = CapiModel(cso, "tct_prof_c", cdata), gc.GpuModel(so, name, data, dim)
    try:
        g.profile(reset=True)
        for seed in range(3):
            q = np.random.default_rng(seed).normal(scale=0.3, size=dim)
            rc1, l1, g1 = cpu(q)
            rc2, l2, g2 = g(q)
            assert rc1 == rc2 == 0
            assert abs(l2 - l1) / abs(l1) < 1e-10
            assert np.max(np.abs(g2 - g1)) / np.max(np.abs(g1)) < 1e-10
        st, inside = g.profile(reset=True)
        assert st.shape == (len(info["gpu_kernels"]), len(gc.STAGES))
        assert st[:, gc.STAGES.index("kernel")].sum() > 0 and inside >= st.sum() > 0
        assert g.sync_ns(10) >= 0
    finally:
        g.close()


def test_cpu_target_buffers_are_released():
    """The CPU stand-in buffers free their memory: creating and freeing a many-chain state with
    about 80 MB of buffers fifty times does not grow the process by gigabytes."""
    import resource

    import chains_check

    from pytensor_mojo import gpu_chains as gch
    cm = gch.compile_model_chains(chains_check.models()["eight_schools"](), "tct_free", "float64", target="cpu")
    q = np.zeros((200_000, cm.dim))
    try:
        cm.start(q[:10])
        cm.close()
        rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)  # noqa: E731
        before = rss()
        for i in range(50):
            cm.start(q[: 199_000 + i])        # a different chain count each time: a new state
        grown = rss() - before
    finally:
        cm.close()
    assert grown < 1e9, grown
