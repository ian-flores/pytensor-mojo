"""Elementwise scalar ops of issue #22: trig / hyperbolic, rounding, Mod / IntDiv, bitwise, Cast.

Each test compiles one MOJO_ND function with many outputs and checks it against PyTensor's C
backend (and NumPy where the semantics agree), on vectors long enough for the SIMD loop and the
scalar tail, on matrices (unfused N-d loop) and on 0-d inputs (scalar path).
"""
import pathlib
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND, CapiModel, compile_model_capi  # noqa: E402

sys.path.insert(0, str(ROOT / "bench"))

rng = np.random.default_rng(22)
# PyTensor's C backend proper (the default mode may run some of these ops in Python object mode)
C_MODE = pytensor.compile.mode.Mode(linker="cvm", optimizer="fast_run")


def same_as_c(ins, outs, vals, rtol=1e-15, atol=0.0):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs, mode=C_MODE)
    res = f(*vals)
    for k, (a, b) in enumerate(zip(res, g(*vals))):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True, err_msg=f"output {k}")
    return res


def _pad(v, n=37):
    """Edge values followed by random fill, so edges land in both SIMD lanes and the tail."""
    v = np.asarray(v, dtype=np.float64)
    return np.concatenate([v, rng.choice(v, size=max(0, n - len(v)))])


UNARY = {
    "tan": (pt.tan, np.tan, [0.0, -0.0, 1e-300, 0.5, -1.2, 1.5707963267948966, 3.0, -100.0, 1e6]),
    "sinh": (pt.sinh, np.sinh, [0.0, -0.0, 1e-10, -0.3, 2.0, -20.0, 700.0, 711.0, -711.0]),
    "cosh": (pt.cosh, np.cosh, [0.0, -0.0, 1e-10, -0.3, 2.0, -20.0, 700.0, 711.0, -711.0]),
    "arcsin": (pt.arcsin, np.arcsin, [0.0, -0.0, 1e-12, 0.5, -0.999999, 1.0, -1.0, 1.5]),
    "arccos": (pt.arccos, np.arccos, [0.0, -0.0, 1e-12, 0.5, -0.999999, 1.0, -1.0, -1.5]),
    "arctan": (pt.arctan, np.arctan, [0.0, -0.0, 1e-300, 0.5, -3.0, 1e300, -np.inf, np.inf]),
    "arcsinh": (pt.arcsinh, np.arcsinh, [0.0, -0.0, 1e-300, 0.5, -3.0, 1e300, -1e300, np.inf]),
    "arccosh": (pt.arccosh, np.arccosh, [1.0, 1.0 + 1e-12, 1.5, 10.0, 1e300, np.inf, 0.5]),
    "arctanh": (pt.arctanh, np.arctanh, [0.0, -0.0, 1e-300, 0.5, -0.999999999, 1.0, -1.0, 2.0]),
}


def test_trig_hyperbolic_vector_matrix_scalar():
    vals = {k: _pad(v) for k, (_, _, v) in UNARY.items()}
    xs = [pt.dvector(k) for k in UNARY]
    with np.errstate(all="ignore"):
        res = same_as_c(xs, [op(v) for v, (op, _, _) in zip(xs, UNARY.values())], list(vals.values()))
        for r, (k, (_, ref, _)) in zip(res, UNARY.items()):
            np.testing.assert_allclose(r, ref(vals[k]), rtol=1e-15, equal_nan=True, err_msg=k)
    # unfused N-d loop and the 0-d scalar path
    M, s = pt.dmatrix("M"), pt.dscalar("s")
    outs = [op(M / 4) for op, _, _ in UNARY.values()] + [op(s) for op, _, _ in UNARY.values()]
    with np.errstate(all="ignore"):
        same_as_c([M, s], outs, [rng.uniform(-3.5, 3.5, size=(3, 11)) + 4.5 * (rng.random((3, 11)) < 0.2), 0.75])


def test_arctan2_quadrants_zeros_infs():
    y, x = pt.dvector("y"), pt.dvector("x")
    e = [0.0, -0.0, 1.0, -1.0, 1e-300, -2.5, np.inf, -np.inf, np.nan]
    yy, xx = (a.ravel() for a in np.meshgrid(e, e))
    res = same_as_c([y, x], [pt.arctan2(y, x)], [yy, xx])
    np.testing.assert_allclose(res[0], np.arctan2(yy, xx), rtol=1e-15, equal_nan=True)
    assert np.array_equal(np.signbit(res[0]), np.signbit(np.arctan2(yy, xx)))   # signed zeros kept
    # gradient (dy, dx) and a 0-d pair
    ys, xs_ = pt.dscalar("ys"), pt.dscalar("xs")
    same_as_c([ys, xs_], [pt.arctan2(ys, xs_), *pytensor.grad(pt.arctan2(ys, xs_), [ys, xs_])], [-0.4, -2.0])


def test_rounding_halves_and_large_values():
    x = pt.dvector("x")
    half = np.arange(-6, 7) + 0.5
    v = np.concatenate([half, [0.0, -0.0, 0.49999999999999994, -0.49999999999999994, 2.0 ** 52 + 1, -(2.0 ** 52) - 1,
                               2.0 ** 52 - 0.5, 4503599627370495.5, 1e300, -1e300, np.inf, -np.inf, np.nan,
                               2.7, -2.7, 1e-300]]).astype(np.float64)
    v = _pad(v, 41)
    res = same_as_c([x], [pt.round(x), pt.round(x, mode="half_away_from_zero"), pt.trunc(x),
                          pt.round(x, mode="half_to_even")], [v])
    np.testing.assert_array_equal(res[0], np.round(v))
    np.testing.assert_array_equal(res[1][:13], half + np.sign(half) * 0.5)    # halves away from zero
    np.testing.assert_array_equal(res[1][15:17], [0.0, -0.0])                  # 0.49999999999999994
    np.testing.assert_array_equal(res[2], np.trunc(v))
    s = pt.dscalar("s")
    same_as_c([s], [pt.round(s), pt.round(s, mode="half_away_from_zero"), pt.trunc(s)], [-2.5])


def test_float_mod_intdiv_signs_match_c_backend():
    x, y = pt.dvector("x"), pt.dvector("y")
    e = [0.0, -0.0, 0.3, -0.3, 1.0, -1.0, 2.5, -2.5, 7.0, -7.0, 1e-20, -1e-20, 1e17, -1e17, np.inf, -np.inf, np.nan]
    xx, yy = (a.ravel() for a in np.meshgrid(e, e))
    with np.errstate(all="ignore"):
        res = same_as_c([x, y], [x % y, x // y], [xx, yy])
        ok = (yy != 0) & np.isfinite(xx) & np.isfinite(yy)
        np.testing.assert_allclose(res[0][ok], np.mod(xx, yy)[ok], rtol=1e-15)
        # the C backend's float // is floor(x / y) per sign case; NumPy agrees on these values
        np.testing.assert_allclose(res[1][ok], np.floor_divide(xx, yy)[ok], rtol=1e-15)
    # random draws, the N-d loop and the scalar path
    a, b = rng.normal(scale=10, size=(4, 13)), rng.normal(scale=3, size=(4, 13))
    M, N, s, t = pt.dmatrix("M"), pt.dmatrix("N"), pt.dscalar("s"), pt.dscalar("t")
    same_as_c([M, N, s, t], [M % N, M // N, s % t, s // t], [a, b, -7.5, 2.0])


def test_integer_mod_intdiv_floor_semantics():
    i, j = pt.lvector("i"), pt.lvector("j")
    e = np.array([0, 1, -1, 2, -2, 3, -3, 7, -7, 10, -10, 2 ** 40 + 3, -(2 ** 40) - 3], dtype=np.int64)
    ii, jj = (a.ravel() for a in np.meshgrid(e, e))
    nz = jj != 0
    ii, jj = ii[nz], jj[nz]
    outs = [(i % j).astype("float64"), (i // j).astype("float64"), (i % 3 + i // -4).astype("float64")]
    assert (i % j).dtype == "int64" and (i // j).dtype == "int64"
    res = same_as_c([i, j], outs, [ii, jj])
    np.testing.assert_array_equal(res[0], ii % jj)
    np.testing.assert_array_equal(res[1], ii // jj)
    # zero divisor: 0, as NumPy (PyTensor's C code raises ZeroDivisionError instead)
    f = pytensor.function([i, j], outs[:2], mode=MOJO_ND)
    z = f(np.array([5, -5, 0]), np.array([0, 0, 0]))
    np.testing.assert_array_equal(z[0], [0, 0, 0])
    np.testing.assert_array_equal(z[1], [0, 0, 0])


def test_bitwise_ops_on_integers_and_bools():
    i, j = pt.lvector("i"), pt.lvector("j")
    a = np.array([0, 1, -1, 5, -6, 12, 255, -256, 2 ** 40 + 7, -(2 ** 33), 3, 8, 9], dtype=np.int64)
    b = np.array([0, 3, 7, -1, 9, -12, 15, 1, 2 ** 35 - 1, 2 ** 20, -4, 8, 1], dtype=np.int64)
    a, b = np.tile(a, 3), np.tile(b[::-1], 3)
    outs = [(i & j).astype("float64"), (i | j).astype("float64"), (i ^ j).astype("float64"),
            (~i).astype("float64"), ((i & 6) + (j ^ 3)).astype("float64")]
    res = same_as_c([i, j], outs, [a, b])
    for r, ref in zip(res, [a & b, a | b, a ^ b, ~a, (a & 6) + (b ^ 3)]):
        np.testing.assert_array_equal(r, ref)
    # bools: XOR / Invert / AND / OR on comparison results
    x, y = pt.dvector("x"), pt.dvector("y")
    bx, by = x > 0, y > 0
    one, zero = np.float64(1), np.float64(0)    # Python floats would make the switches float32
    outs = [pt.switch(bx ^ by, one, zero), pt.switch(~bx, x, y),
            pt.switch(bx & ~by, np.float64(2), -one) + pt.switch(bx | by, one, zero)]
    same_as_c([x, y], outs, [rng.normal(size=29), rng.normal(size=29)])
    # narrow dtypes wrap in their own width (uint8 / int8 inputs are not bound by the linker,
    # so reach them through casts from int64)
    k = pt.lvector("k")
    same_as_c([k], [(~k.astype("uint8")).astype("float64"), (k.astype("int8") & -3).astype("float64")],
              [np.array([0, 1, 200, 255, 300, -1, 77, 1000], np.int64)])


def test_cast_inside_elemwise():
    x, i = pt.dvector("x"), pt.lvector("i")
    v = _pad([0.0, -0.0, 0.5, -0.5, 1.9999, -1.9999, 2.5, -3.7, 1e15 + 0.5, -1e15 - 0.5, 1.0 / 3.0, 1e-300, 1.0e18 + 0.5], 29)
    iv = np.array([0, 1, -1, 127, 128, 255, 256, -129, 2 ** 31 + 5, -(2 ** 31) - 5, 2 ** 40], dtype=np.int64)
    iv = np.tile(iv, 3)
    outs = [
        pt.cast(x, "int64").astype("float64"),                    # truncation toward zero
        pt.cast(x, "float32").astype("float64"),                  # rounds to float32 (overflow -> inf)
        pt.cast(x, "bool").astype("float64"),                     # nonzero -> 1
        pt.cast(pt.cast(x, "int64") * 2 + 1, "float64") / 4,      # integer arithmetic between casts
        pt.cast(x > 0.3, "int64").astype("float64") * x,          # bool -> int64 -> float
    ]
    with np.errstate(all="ignore"):
        res = same_as_c([x], outs, [v])
    np.testing.assert_array_equal(res[0], np.trunc(v))
    np.testing.assert_array_equal(res[1], v.astype(np.float32).astype(np.float64))
    # float32 rounding and overflow to inf (out of int64 range, so not cast to int above)
    big = _pad([3.5e38, -3.5e38, 3.4028235e38, 1e-46, 1.0 + 2.0 ** -30, np.inf, np.nan], 11)
    with np.errstate(all="ignore"):
        res = same_as_c([x], [pt.cast(x, "float32").astype("float64")], [big])
        np.testing.assert_array_equal(res[0], big.astype(np.float32).astype(np.float64))
    outs = [pt.cast(i, "int8").astype("float64"), pt.cast(i, "uint8").astype("float64"),
            pt.cast(i, "int32").astype("float64"), pt.cast(i, "float64") * 0.5, pt.cast(i, "bool").astype("float64")]
    res = same_as_c([i], outs, [iv])
    np.testing.assert_array_equal(res[0], iv.astype(np.int8))
    np.testing.assert_array_equal(res[1], iv.astype(np.uint8))
    np.testing.assert_array_equal(res[2], iv.astype(np.int32))
    # scalar path and N-d loop
    s, M = pt.dscalar("s"), pt.dmatrix("M")
    same_as_c([s, M], [pt.cast(s, "int64").astype("float64"), pt.cast(M * 3, "int64").astype("float64") + M],
              [-2.75, rng.normal(size=(3, 10))])


def test_gradients_compile_and_match():
    x = pt.dvector("x")
    ops = [pt.tan, pt.sinh, pt.cosh, pt.arcsin, pt.arccos, pt.arctan, pt.arcsinh, pt.arctanh]
    v = rng.uniform(-0.9, 0.9, size=23)
    outs = [pytensor.grad(pt.sum(op(x) * x), x) for op in ops]
    outs.append(pytensor.grad(pt.sum(pt.arccosh(1.5 + x * x)), x))
    outs.append(pytensor.grad(pt.sum(pt.arctan2(x, 1.0 - x) + pt.arctan2(2.0, x)), x))
    # piecewise-constant ops: PyTensor defines zero gradients through them
    outs.append(pytensor.grad(pt.sum(pt.round(x * 3) * x + pt.trunc(x * 5) * x + (x * 4) // 1.3 * x + (x * 7) % 1.1), x))
    # 1e-13: the gradient formulas are fused into different expression orders than the C backend's
    same_as_c([x], outs, [v], rtol=1e-13, atol=1e-14)


def test_vonmises_prior_compiles_and_matches_pymc():
    pm = pytest.importorskip("pymc")
    with pm.Model() as model:
        mu = pm.VonMises("mu", mu=np.float64(0.3), kappa=np.float64(2.0))
        pm.Normal("y", mu, np.float64(1.0), observed=np.array([0.1, 0.5, -0.2]))
    from phase4_census import census_graph
    mt, ms = missing_ops(census_graph(model))
    assert not mt and not ms, (mt, ms)
    so, data, _dim, _ = compile_model_capi(model, "vonmises22")
    cm = CapiModel(so, "vonmises22", data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    (name,) = model.initial_point()
    r = np.random.default_rng(7)
    for u in np.concatenate([[-np.pi + 1e-9, 0.0, 0.3, np.pi - 1e-9], r.uniform(-np.pi, np.pi, size=20)]):
        rc, lp, g = cm(np.array([u]))
        assert rc == 0
        np.testing.assert_allclose(lp, lpf({name: u}), rtol=1e-12)
        np.testing.assert_allclose(g, dlf({name: u}), rtol=1e-12, atol=1e-13)
