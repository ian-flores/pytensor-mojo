"""Phase 8: the fusion planner sees through broadcast-dim DimShuffles; SIMD generic Dot.

diamonds- and accel_gp-style graphs used to fall back to scalar Dot loops because PyTensor
computes the gradient's ``(y - mu) / sigma^2`` as a 2-D ``(n, 1)`` Elemwise (after an
ExpandDims), and ``sqrt(spd) * z`` as a ``(k, 1)`` Elemwise feeding ``X @ .``.
``pytensor_mojo.fusion_rewrites`` sinks those size-1 dims so the 1-D loops fuse.
"""
import pathlib
import sys

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pymc.blocking import DictToArrayBijection, RaveledVars  # noqa: E402

from pytensor_mojo.ndlinker import MOJO_ND, CapiModel, compile_model_capi  # noqa: E402

f64 = np.float64
rng = np.random.default_rng(8)


def diamonds_like(N=2000, K=24):
    X = rng.normal(size=(N, K)); y = 8 + X @ rng.normal(size=K) * 0.3 + rng.normal(size=N)
    with pm.Model() as m:
        b = pm.Normal("b", f64(0), f64(1), shape=K)
        a = pm.StudentT("a", nu=f64(3), mu=f64(8), sigma=f64(10))
        s = pm.HalfStudentT("s", nu=f64(3), sigma=f64(10))
        pm.Normal("y", mu=a + pt.dot(X, b), sigma=s, observed=y)
    return m


def accel_gp_like(N=133, K=20):
    X = rng.normal(size=(N, K)); lam2 = np.linspace(0.1, 3.0, K); y = rng.normal(size=N)
    with pm.Model() as m:
        a = pm.StudentT("a", nu=f64(3), mu=f64(0), sigma=f64(10))
        sd = pm.HalfStudentT("sd", nu=f64(3), sigma=f64(10))
        ls = pm.InverseGamma("ls", alpha=f64(1.1), beta=f64(0.2))
        z = pm.Normal("z", f64(0), f64(1), shape=K)
        spd = sd ** 2 * (f64(np.sqrt(2 * np.pi)) * ls) * pt.exp(-0.5 * ls ** 2 * lam2)
        pm.Normal("y", mu=a + pt.dot(X, pt.sqrt(spd) * z), sigma=f64(1.5), observed=y)
    return m


def _body(info, sym):
    return info["source"].split(f"def _run_{sym}")[1].split("@export")[0]


def _check_vs_pymc(model, so, sym, data, dim, n=21):
    cm = CapiModel(so, sym, data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    ip = model.initial_point()
    info = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info
    r = np.random.default_rng(1)
    for s in np.repeat([0.1, 0.5, 1.0], n // 3):
        x = r.normal(scale=s, size=dim)
        p = DictToArrayBijection.rmap(RaveledVars(x, info))
        rc, lp, g = cm(x)
        assert rc == 0
        np.testing.assert_allclose(lp, lpf(p), rtol=1e-10)
        gr = dlf(p)
        np.testing.assert_allclose(g, gr, rtol=1e-10, atol=1e-9 * max(1.0, np.max(np.abs(gr))))


@pytest.mark.parametrize("builder,sym", [(diamonds_like, "f8_diamonds"), (accel_gp_like, "f8_accelgp")])
def test_model_fuses_and_matches_pymc(builder, sym):
    model = builder()
    so, data, dim, info = compile_model_capi(model, sym)
    body = _body(info, sym)
    # every Dot is fused into a data loop: no generic Dot fallback left
    assert "# dot:" not in body, [l for l in body.splitlines() if "# dot:" in l]
    # and no N-length intermediates: the workspace is a small static stack array
    assert "unsafe_alloc[Float64](" not in body and "Array[Float64, " in body
    _check_vs_pymc(model, so, sym, data, dim)


def test_sink_rewrite_turns_column_elemwise_into_1d():
    from pytensor.compile.mode import Mode
    from pytensor.tensor.elemwise import Elemwise

    from pytensor_mojo import fusion_rewrites
    from pytensor_mojo.ndlinker import QUERY, _Capture, flat_logp_grad
    q, lp, g, _dim = flat_logp_grad(diamonds_like(N=300))
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    before = _Capture.sink[-1]
    col = lambda fg: [n for n in fg.apply_nodes if isinstance(n.op, Elemwise)  # noqa: E731
                      and n.outputs[0].type.ndim == 2 and n.outputs[0].type.shape[1] == 1]
    assert col(before), "PyTensor no longer produces the (n, 1) Elemwise; revisit the rewrite"
    after = fusion_rewrites.prepare(before)
    assert not col(after)
    assert col(before), "prepare() must not mutate the linker's graph"


@pytest.mark.parametrize("case", ["matvec", "matT_vec", "matmat", "vecmat"])
def test_generic_dot_paths_match_c_backend(case):
    M, v, M2 = pt.dmatrix("M"), pt.dvector("v"), pt.dmatrix("M2")
    expr = {"matvec": M @ v, "matT_vec": M.T @ v, "matmat": M @ M2, "vecmat": v @ M}[case]
    ins = {"matvec": [M, v], "matT_vec": [M, v], "matmat": [M, M2], "vecmat": [v, M]}[case]
    f = pytensor.function(ins, expr, mode=MOJO_ND)
    g = pytensor.function(ins, expr)
    for m, k in [(13, 37), (8, 8), (3, 1), (40, 5)]:
        vals = {"matvec": [rng.normal(size=(m, k)), rng.normal(size=k)],
                "matT_vec": [rng.normal(size=(k, m)), rng.normal(size=k)],
                "matmat": [rng.normal(size=(m, k)), rng.normal(size=(k, 11))],
                "vecmat": [rng.normal(size=m), rng.normal(size=(m, k))]}[case]
        np.testing.assert_allclose(f(*vals), g(*vals), rtol=1e-12, atol=1e-13)
    expect = {"matvec": "simd over k", "matT_vec": "simd axpy over i", "matmat": "simd axpy over j",
              "vecmat": "simd axpy over i"}[case]
    assert f"# dot: {expect}" in f.vm.jit_fn.mojo_source
