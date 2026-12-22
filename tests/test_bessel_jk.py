"""Bessel J0, J1, Jv and Kve (issue #19).

Faster subset of bench/bessel_jk_accuracy.py (100k points per function there) against the
40-digit Decimal references in bench/hiprec_bessel.py. The error unit is ulp of the result,
except past J's turning point (|x| > 8 for J0, J1; |x| > |n| for J_n), where it is ulp of
max(|J|, sqrt(2 / (pi |x|))) (see the bench docstring). Limits are a little above the measured
maxima in docs/accuracy.md:
  * J0, J1 <= 7 ulp (measured 6.0): the five factored zeros and the fitted remainder on
    1 < |x| <= 8 (also next to the first two zeros, held to relative accuracy); 3.5 ulp of the
    envelope above.
  * J_n grows with the order (recurrences): |n| = 2, 3 <= 10 (measured 7.7), |n| = 10 <= 14
    (10.7), |n| = 50 <= 45 ulp (36.7; SciPy 474 ulp on the same points).
  * exp(x) K_v(x): orders 0, 1, 2, +-0.5 <= 5 ulp (3.9), +-2.5, +-4.5 <= 6 (4.6), 7 <= 9 (6.9),
    49.5, 50 <= 35 ulp (28.9): the upward recurrence rounds once per unit of order.
"""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.special as sp
from pytensor.compile.mode import Mode

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import bessel_jk_accuracy as acc  # noqa: E402

from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

PY = Mode(linker="py", optimizer="fast_compile")   # scipy impls everywhere

ULP = {"j0": 7, "j1": 7, "jv2": 10, "jv-3": 10, "jv10": 14, "jv50": 45,
       "kve0": 5, "kve1": 5, "kve2": 5, "kve7": 9, "kve50": 35,
       "kve0.5": 5, "kve2.5": 6, "kve-4.5": 6, "kve49.5": 35}


@pytest.mark.parametrize("name", list(ULP))
def test_accuracy_subset(name):
    for r in acc.measure(name, 4000, workers=4):
        assert r["max_ulp"] <= ULP[name], r


def test_special_values():
    x = pt.dvector("x")
    f = pytensor.function([x], [pt.j0(x), pt.j1(x), pt.jv(2, x), pt.jv(-3, x), pt.kve(0, x), pt.kve(1, x),
                                pt.kve(3, x), pt.kve(2.5, x)], mode=MOJO_ND)
    inf, nan = np.inf, np.nan
    xs = np.array([0.0, -0.0, inf, -inf, nan, 1e-310, -1e-310, -2.0, 1e300, -1e300])
    j0, j1, j2, jm3, k0, k1, k3, k25 = f(xs)
    assert list(j0[:4]) == [1, 1, 0, 0] and np.isnan(j0[4]) and j0[5] == 1
    assert j1[0] == 0 and j1[2] == 0 and j1[3] == 0 and np.isnan(j1[4])
    assert j1[5] == 5e-311 and j1[6] == -5e-311 and np.signbit(j1[1])        # J1(x) ~ x/2, odd
    assert j2[0] == 0 and j2[2] == 0 and np.isnan(j2[4]) and j2[5] == 0
    assert jm3[0] == 0 and jm3[2] == 0 and np.isnan(jm3[4])
    # symmetries: J_n(-x) = (-1)^n J_n(x), J_-n = (-1)^n J_n
    np.testing.assert_allclose([j0[7], j1[7], j2[7], jm3[7]], sp.jv([0, 1, 2, -3], -2.0), rtol=1e-15)
    # J_n(1e300): scipy's jv is wrong this far out; the values are from bench/hiprec_bessel.py
    np.testing.assert_allclose(j2[8:10], [7.860673062724093e-151] * 2, rtol=1e-14)
    np.testing.assert_allclose(jm3[8:10], [-1.3681360450342481e-151, 1.3681360450342481e-151], rtol=1e-14)
    for k in (k0, k1, k3, k25):           # K_v(0) = inf, K_v(x < 0) = NaN, exp(x) K_v(x) -> 0 at inf
        assert k[0] == inf and k[1] == inf and k[2] == 0 and np.isnan(k[3]) and np.isnan(k[4])
        assert np.isnan(k[6]) and np.isnan(k[7])
        # exp(x) K_v(x) -> sqrt(pi / 2x) (scipy's kve gives NaN at 1e300)
        np.testing.assert_allclose(k[8], np.sqrt(np.pi / 2e300), rtol=1e-15)
    # K0(x) ~ -log(x/2) - gamma at subnormal x (SciPy returns inf), K1(x) ~ 1/x overflows
    np.testing.assert_allclose(k0[5], -np.log(5e-311) - np.euler_gamma, rtol=1e-15)
    assert k1[5] == inf and k3[5] == inf and k25[5] == inf


def test_kv_iv_helpers():
    """pt.kv (kve * exp(-x)) and pt.iv (ive * exp(|x|)) over the supported orders."""
    x = pt.dvector("x")
    f = pytensor.function([x], [pt.kv(1.5, x), pt.kv(4, x), pt.iv(2, x)], mode=MOJO_ND)
    xv = np.linspace(0.05, 30, 41)
    a, b, c = f(xv)
    np.testing.assert_allclose(a, sp.kv(1.5, xv), rtol=1e-14)
    np.testing.assert_allclose(b, sp.kv(4, xv), rtol=1e-14)
    np.testing.assert_allclose(c, sp.iv(2, xv), rtol=1e-14)


GRAD_CASES = {
    "j0 (needs j1)": (pt.j0, lambda r: r.uniform(-30, 30, 61)),
    "j1 (needs jv order 2)": (pt.j1, lambda r: r.uniform(-30, 30, 61)),
    "jv order 3 (needs 2, 4)": (lambda v: pt.jv(3, v), lambda r: r.uniform(-30, 30, 61)),
    "jv order -2": (lambda v: pt.jv(-2, v), lambda r: r.uniform(-30, 30, 61)),
    "kve order 0 (needs -1)": (lambda v: pt.kve(0, v), lambda r: np.exp(r.uniform(-5, 5, 61))),
    "kve order 1": (lambda v: pt.kve(1, v), lambda r: np.exp(r.uniform(-5, 5, 61))),
    "kve order 0.5 (needs -0.5)": (lambda v: pt.kve(0.5, v), lambda r: np.exp(r.uniform(-5, 5, 61))),
    "kve order 2.5": (lambda v: pt.kve(2.5, v), lambda r: np.exp(r.uniform(-5, 5, 61))),
    "kv order 3": (lambda v: pt.kv(3, v), lambda r: np.exp(r.uniform(-3, 3, 61))),
}


@pytest.mark.parametrize("name", list(GRAD_CASES))
def test_gradients_vs_scipy_backend(name):
    op, gen = GRAD_CASES[name]
    x = pt.dvector("x")
    cost = pt.sum(op(x) * pt.arange(1, 62))
    outs = [cost, pytensor.grad(cost, x)]
    xv = gen(np.random.default_rng(7))
    got = pytensor.function([x], outs, mode=MOJO_ND)(xv)
    want = pytensor.function([x], outs, mode=PY)(xv)
    # J past its first zeros is accurate relative to its envelope, not to itself (as SciPy's)
    atol = 1e-13 if name.startswith("j") else 0
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=atol)


def test_orders_must_be_constant_and_supported():
    v, x = pt.dvector("v"), pt.dvector("x")
    for expr, op in ((pt.jv(v, x), "Jv"), (pt.kve(v, x), "Kve")):
        with pytest.raises(NotImplementedError, match=op):
            pytensor.function([v, x], expr, mode=MOJO_ND)
        fg = pytensor.function([v, x], expr).maker.fgraph
        assert any(s.startswith(op + "[") for s in missing_ops(fg)[1])
    for expr, op in ((pt.jv(2.5, x), "Jv"), (pt.jv(51, x), "Jv"), (pt.kve(0.3, x), "Kve"), (pt.kve(50.5, x), "Kve")):
        with pytest.raises(NotImplementedError, match=op):
            pytensor.function([x], expr, mode=MOJO_ND)
    # constant orders inside a fused Composite
    f = pytensor.function([x], [pt.exp(pt.jv(4, x) * 2 + 1), pt.kve(-1.5, x) * x + pt.j1(x)], mode=MOJO_ND)
    xv = np.linspace(0.1, 40, 37)
    a, b = f(xv)
    np.testing.assert_allclose(a, np.exp(sp.jv(4, xv) * 2 + 1), rtol=1e-14)
    np.testing.assert_allclose(b, sp.kve(-1.5, xv) * xv + sp.j1(xv), rtol=1e-13, atol=1e-15)


def test_kernels_are_the_same_under_libm_flag():
    """J0 and J1 keep the vectorized kernels under PYTENSOR_MOJO_LIBM=1 (like Bessel I)."""
    code = ("import sys; sys.path.insert(0, '.');"
            "from pytensor_mojo import mojo_math as mm;"
            "print(mm.LIBM, mm.call('j0', 'W', 'x'), mm.call('j1', 'W', 'x'))")
    env = dict(os.environ, PYTENSOR_MOJO_LIBM="1")
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, env=env, capture_output=True, text=True).stdout
    assert out.split() == ["True", "sj0[W](x)", "sj1[W](x)"]
