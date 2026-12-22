"""N-d Elemwise loops: short last axes still use SIMD, and Elemwise -> Sum over any axes is one
pass with nothing stored (the media mix model's adstock pattern). Checked against the C backend."""
import pathlib
import re
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.compile.mode import Mode

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndcodegen import build_library  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND, QUERY, _Capture  # noqa: E402

rng = np.random.default_rng(21)


def same_as_c(ins, outs, vals, rtol=1e-12):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-12)


def source_of(ins, outs, name):
    _Capture.sink.clear()
    pytensor.function(ins, outs, mode=Mode(_Capture(), QUERY))
    _, info = build_library(_Capture.sink[-1], name)
    return info["source"].split(f"def _run_{name}")[1].split(f"def {name}_run")[0]


def arena_size(body):
    m = re.search(r"unsafe_alloc\[Float64\]\((\d+)\)", body)
    return int(m.group(1)) if m else 0


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 9, 13])
def test_short_last_axis_matches_c(n):
    A = pt.dtensor3("A", shape=(3, 4, n))
    b = pt.dvector("b", shape=(n,))
    out = [pt.exp(A * 0.3) * b + pt.log1p(A ** 2), (pt.tanh(A) * b).sum(axis=-1)]
    same_as_c([A, b], out, [rng.normal(size=(3, 4, n)), rng.normal(size=n)])


def test_short_last_axis_uses_narrower_simd_steps():
    A = pt.dtensor3("A", shape=(5, 7, 6))
    b = pt.dvector("b", shape=(6,))
    body = source_of([A, b], [pt.exp(A) * b], "sla")
    assert re.search(r"while i\d+ \+ 4 <= 6:", body) and re.search(r"while i\d+ \+ 2 <= 6:", body)
    assert not re.search(r"while i\d+ \+ W <= 6:", body)     # an 8-wide step can never run


@pytest.mark.parametrize("axis", [(0,), (1,), (2,), (3,), (0, 1), (0, 2), (1, 3), (0, 1, 2), (1, 2, 3), (0, 3)])
def test_elemwise_then_sum_over_any_axes_matches_c(axis):
    X = pt.dtensor4("X", shape=(3, 5, 4, 6))
    w = pt.dmatrix("w", shape=(4, 6))
    v = pt.dvector("v", shape=(5,))
    out = (X * pt.exp(w)[None, None, :, :] + v[None, :, None, None]).sum(axis=axis)
    cost = (out ** 2).sum()
    same_as_c([X, w, v], [out, *pytensor.grad(cost, [X, w, v])],
              [rng.normal(size=(3, 5, 4, 6)), rng.normal(size=(4, 6)), rng.normal(size=5)])


def test_sum_is_not_fused_when_the_product_has_another_use():
    X = pt.dtensor3("X", shape=(4, 5, 6))
    w = pt.dvector("w", shape=(6,))
    p = X * w
    same_as_c([X, w], [p.sum(axis=1) + p[:, 0, :], p.sum(axis=0)], [rng.normal(size=(4, 5, 6)), rng.normal(size=6)])


def test_media_mix_model_stores_no_4d_temporary():
    """sum_l x[g, t, l, c] * w[l, c] and its gradient: the (G, T, L, C) products are never
    stored, forward or backward."""
    sys.path.insert(0, str(ROOT / "bench"))
    import launch_models

    from pytensor_mojo.ndlinker import compile_model_capi
    G, T, C, L = 4, 40, 3, 6
    model = launch_models.geo_mmm(G=G, T=T, C=C, L=L)
    _, _, _, info = compile_model_capi(model, "mmm4d")
    body = info["source"].split("def _run_mmm4d")[1].split("def mmm4d_run")[0]
    assert arena_size(body) < G * T * L * C


def test_vector_tanh_matches_libm():
    x = pt.dvector("x", shape=(64,))
    vals = np.concatenate([rng.normal(size=40), [0.0, -0.0, 1e-300, -1e-300, 1e-9, -1e-9, 0.3, -0.3, 5.0, -5.0,
                                                  19.0, -19.0, 25.0, -25.0, 400.0, -400.0, 710.0, -710.0, 1e30,
                                                  -1e30, np.inf, -np.inf, np.nan, 2.2e-308]])
    f = pytensor.function([x], pt.tanh(x), mode=MOJO_ND)
    got, ref = f(vals), np.tanh(vals)
    np.testing.assert_allclose(got, ref, rtol=1e-15, atol=0)
    assert np.array_equal(np.signbit(got[40:42]), np.signbit(ref[40:42]))
    body = source_of([x], [pt.tanh(x)], "vtanh")
    assert "stanh[" in body and '"tanh"' not in body


@pytest.mark.parametrize("axis", [None, (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
@pytest.mark.parametrize("n", [1, 3, 6, 21])
def test_sum_of_a_stored_array_matches_c(axis, n):
    """Sums of buffers with other uses (not fused into the producing loop)."""
    X = pt.dtensor3("X", shape=(3, 5, n))
    e = pt.exp(X * 0.2)
    same_as_c([X], [e.sum(axis=axis), e[:, 0, :] * 2.0, pt.cast((X > 0).sum(axis=axis), "float64")], [rng.normal(size=(3, 5, n))])


def test_sum_of_a_stored_array_keeps_no_running_sum_in_memory():
    X = pt.dtensor3("X", shape=(5, 104, 4))
    e = pt.exp(X)
    body = source_of([X], [e.sum(axis=2), e.sum(axis=(0, 1)), e], "rsum")
    assert not re.search(r"\] \+= w\d+\[unsafe_offset=", body)      # no element-at-a-time accumulation


def test_simd_steps_keep_the_classic_loop_shape_for_the_gpu_generators():
    """The GPU generators rewrite the CPU generator's loops by pattern (a W-wide loop followed
    by a scalar tail), so they turn the narrower steps off."""
    from pytensor_mojo import ndcodegen as nd
    cg = nd.Codegen.__new__(nd.Codegen)
    cg.W, cg.narrow_steps = 8, True
    assert cg._simd_steps("6") == [("4", "4"), ("2", "2")]
    assert cg._simd_steps("13") == [("W", "W"), ("4", "4"), ("1", "1")]
    assert cg._simd_steps("n7") == [("W", "W"), ("1", "1")]
    cg.narrow_steps = False
    for n in ("6", "8", "13", "n7"):
        assert cg._simd_steps(n) == [("W", "W"), ("1", "1")]


def test_gpu_generators_turn_narrow_steps_off_and_know_the_vector_tanh():
    import inspect

    from pytensor_mojo import gpu_chains, gpu_math, gpucodegen
    assert gpu_math.rewrite_calls("var t = stanh[1](x)", {"stanh"}) == "var t = g_tanh(x)"
    assert "narrow_steps = False" in inspect.getsource(gpucodegen.GpuCodegen.__init__)
    assert "narrow_steps = False" in inspect.getsource(gpu_chains)
