"""Compile-only NVIDIA check: the GPU builders with ``PYTENSOR_MOJO_GPU_TARGET=sm_89`` (NVIDIA L4)
build the benchmark models' GPU libraries for an NVIDIA GPU on any machine, with no GPU present.

The libraries are only built and inspected, never loaded or run: this catches Mojo code that
does not compile for NVIDIA (a std.math function without a float64 NVIDIA version, for example)
before a GPU is rented. It says nothing about results, speed or accuracy on the device."""
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "gpu")]
from pytensor_mojo import _paths  # noqa: E402

TARGET = "sm_89"
DTYPES = ["float32", "float64"]


@pytest.fixture(scope="session")
def max_gpu(tmp_path_factory):
    """Skip where mojo cannot import max.gpu: the `max` package comes with the `gpu` extra, which
    an install without it (the wheel test job) does not have."""
    import subprocess
    d = tmp_path_factory.mktemp("maxprobe")
    (d / "probe.mojo").write_text("from max.gpu import thread_idx\n")
    mojo = _paths.find_mojo()
    r = subprocess.run([mojo, "build", str(d / "probe.mojo"), "--emit", "shared-lib", "-o", str(d / "probe.out"),
                        "--target-accelerator", TARGET], check=False, capture_output=True, text=True, env=_paths.mojo_env(mojo))
    if r.returncode != 0:
        if "unable to locate module 'max'" in r.stdout + r.stderr:
            pytest.skip("mojo has no max.gpu: install the gpu extra (pip install 'pytensor-mojo[gpu]')")
        pytest.fail(f"max.gpu probe did not build for {TARGET}:\n{(r.stdout + r.stderr)[-2000:]}")


@pytest.fixture
def nvidia(monkeypatch, max_gpu):
    monkeypatch.setenv("PYTENSOR_MOJO_GPU_TARGET", TARGET)


def _assert_nvidia_library(so, kernels=1):
    """The library holds PTX for ``TARGET`` and no code for any other GPU architecture."""
    b = pathlib.Path(so).read_bytes()
    assert set(re.findall(rb"\.target (sm_\d+)", b)) == {TARGET.encode()}
    assert b.count(b".visible .entry") >= kernels


def _graph(model):
    """The flat logp-and-gradient graph the GPU builders take, as compile_model_* capture it."""
    import pytensor
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndlinker import QUERY, _Capture, flat_logp_grad
    q, lp, g, dim = flat_logp_grad(model)
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    return _Capture.sink[-1], dim


def _build_chains(model, name, dtype):
    # build_chain_library, not compile_model_chains: the latter loads the library
    from pytensor_mojo import gpu_chains as gch
    fg, dim = _graph(model)
    return gch.build_chain_library(fg, name, dim, dtype)


def _cos_model(n=4096):
    """A long data loop calling cos of a parameter (cos of the data alone would be computed once,
    on the host): NVIDIA has no float64 cos in std.math (issue #61)."""
    import pymc as pm
    r = np.random.default_rng(0)
    x = r.uniform(-3, 3, size=n)
    with pm.Model() as m:
        a = pm.Normal("a", np.float64(0), np.float64(1))
        b = pm.Normal("b", np.float64(0), np.float64(1))
        s = pm.HalfNormal("s", np.float64(1))
        pm.Normal("y", a + pm.math.cos(b * x), s, observed=1.0 + np.cos(0.5 * x) + r.normal(scale=0.2, size=n))
    return m


# --- the target setting itself (no compiler needed) ---------------------------------------------

def test_no_target_changes_nothing(monkeypatch):
    monkeypatch.delenv("PYTENSOR_MOJO_GPU_TARGET", raising=False)
    assert _paths.gpu_target() is None and _paths.gpu_build_flags() == []
    assert _paths.gpu_source_digest("src") == _paths.source_digest("src")
    monkeypatch.setenv("PYTENSOR_MOJO_GPU_TARGET", "")
    assert _paths.gpu_build_flags() == [] and _paths.gpu_source_digest("src") == _paths.source_digest("src")


def test_target_is_part_of_the_cache_key(monkeypatch):
    monkeypatch.delenv("PYTENSOR_MOJO_GPU_TARGET", raising=False)
    native = _paths.gpu_source_digest("src")
    monkeypatch.setenv("PYTENSOR_MOJO_GPU_TARGET", "sm_89")
    sm89 = _paths.gpu_source_digest("src")
    assert _paths.gpu_build_flags() == ["--target-accelerator", "sm_89"]
    monkeypatch.setenv("PYTENSOR_MOJO_GPU_TARGET", "sm_80")
    assert len({native, sm89, _paths.gpu_source_digest("src")}) == 3


@pytest.mark.parametrize("path", ["gpucodegen", "gpu_chains"])
def test_builders_pass_the_target_and_key_the_library_by_it(monkeypatch, tmp_path, path):
    """Both builders, with ``mojo build`` replaced by a stub that records its command: no target
    gives today's command and file; a target adds the flag and builds a separately named library,
    so neither is ever found in the cache in place of the other."""
    import phase4_sampling as p4

    from pytensor_mojo import gpu_chains as gch
    from pytensor_mojo import gpucodegen as gc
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
    fg, dim = _graph(p4.poisson_glm())

    def build():
        if path == "gpucodegen":
            return gc.build_gpu_library(fg, "tkey", dim, "float32")[0]
        return gch.build_chain_library(fg, "tkey", dim, "float32")[0]

    monkeypatch.delenv("PYTENSOR_MOJO_GPU_TARGET", raising=False)
    native = build()
    assert calls[-1][1:] == ["build", calls[-1][2], "--emit", "shared-lib", "-o", calls[-1][-1]]
    monkeypatch.setenv("PYTENSOR_MOJO_GPU_TARGET", TARGET)
    sm89 = build()
    assert calls[-1][-2:] == ["--target-accelerator", TARGET] and len(calls) == 2
    assert native != sm89 and native.exists() and sm89.exists()
    # each is found in the cache again under its own setting: no third build
    assert build() == sm89
    monkeypatch.delenv("PYTENSOR_MOJO_GPU_TARGET")
    assert build() == native and len(calls) == 2


# --- building for NVIDIA ------------------------------------------------------------------------

def _large_data():
    import generated_check as gcheck
    return {k: (lambda k=k: gcheck.MODELS[gcheck.FIVE[k][0]](gcheck.FIVE[k][2])) for k in gcheck.LARGE_DATA}


def _many_chain():
    import chains_check
    return chains_check.models()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("which", ["hlr", "poisson_glm", "robust_studentt", "beta_binomial"])
def test_large_data_path_builds_for_nvidia(nvidia, which, dtype):
    from pytensor_mojo import gpucodegen as gc
    so, _, _, info = gc.compile_model_gpu(_large_data()[which](), f"tnv_{which}_{dtype}", dtype)
    assert info["gpu_kernels"]
    _assert_nvidia_library(so, len(info["gpu_kernels"]))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("which", ["eight_schools", "hierarchical_logistic", "robust_studentt", "poisson_glm",
                                   "beta_binomial"])
def test_many_chain_path_builds_for_nvidia(nvidia, which, dtype):
    so, _ = _build_chains(_many_chain()[which](), f"tnvc_{which}_{dtype}", dtype)
    _assert_nvidia_library(so)


@pytest.mark.parametrize("dtype", DTYPES)
def test_batched_chain_path_builds_for_nvidia(nvidia, dtype):
    import pymc as pm

    from pytensor_mojo import gpu_chains as gc
    with pm.Model() as model:
        y = pm.Data("y", np.arange(8.0))
        g = pm.Data("group", np.arange(8) % 2)
        beta = pm.Normal("beta", np.float64(0), np.float64(1), shape=2)
        pm.Normal("obs", beta[g], np.float64(1), observed=y)
    fg, dim, data = gc._chain_graph(model, {"y": np.arange(16.0).reshape(2, 8),
                                            "group": np.arange(16).reshape(2, 8) % 2})
    so, _ = gc.build_chain_library(fg, f"tnvc_batch_{dtype}", dim, dtype, data=data)
    _assert_nvidia_library(so, kernels=2)


@pytest.mark.parametrize("path", ["gpucodegen", "gpu_chains"])
def test_float64_cos_builds_for_nvidia_through_device_math(nvidia, path):
    """cos in a data loop goes through gpu_math's own g_cos, which NVIDIA compiles in float64."""
    from pytensor_mojo import gpucodegen as gc
    if path == "gpucodegen":
        so = gc.compile_model_gpu(_cos_model(), "tnv_cos", "float64")[0]
    else:
        so = _build_chains(_cos_model(), "tnvc_cos", "float64")[0]
    _assert_nvidia_library(so)


@pytest.mark.parametrize("path", ["gpucodegen", "gpu_chains"])
def test_std_cos_in_float64_is_caught_for_nvidia(nvidia, monkeypatch, path):
    """The check catches what a real NVIDIA GPU would refuse: with g_cos calling std.math cos
    (the code before issue #61), the float64 build fails with Mojo's NVIDIA error."""
    from pytensor_mojo import gpu_math
    from pytensor_mojo import gpucodegen as gc
    src = gpu_math.source

    def std_cos(dtype):
        s = src(dtype)
        old = "def g_cos(x: T) -> T:\n    return _g_sincos(x, 1)\n"
        assert old in s
        return s.replace(old, "def g_cos(x: T) -> T:\n    return _gm.cos(x)\n")

    monkeypatch.setattr(gpu_math, "source", std_cos)
    with pytest.raises(RuntimeError, match="float64 is not supported for cos on NVIDIA GPU"):
        if path == "gpucodegen":
            gc.compile_model_gpu(_cos_model(), "tnv_stdcos", "float64")
        else:
            _build_chains(_cos_model(), "tnvc_stdcos", "float64")
