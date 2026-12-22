"""Bessel I, trigamma, polygamma, gamma, exp2, erfinv, erfcinv (issues #19, #21).

Faster subset of bench/special_fns_accuracy.py (which runs 200k points per function), against
the 40-digit Decimal references in bench/hiprec_ref.py. Limits are max ulp over each set, set a
little above the measured maxima in docs/accuracy.md:
  * i0e, i1e, i0, i1 <= 4 ulp: the Taylor piece below |x| = 8 rounds y = x^2/4 (amplified by
    up to ~3.7 at x = 8) and, for the scaled forms, the exp(-x) factor; the large-x kernel
    measured <= 2.4 ulp. Ive order 2 (used by grad(I1)) <= 5 ulp: I_2 Taylor at x near 8.
  * trigamma x > 0 <= 3 ulp (positive recurrence terms summed in double-double); negative x
    (reflection through sin(pi x)) <= 2e-15 relative.
  * polygamma (orders 2, 5) x > 0 <= 8 ulp (libm pow per term, compensated sum, n! and the
    Euler-Maclaurin tail);
    negative x is a direct sum of terms of both signs, so it is bounded in relative terms
    (<= 1e-11; the result has zeros between the poles, where the sum cancels).
  * gamma (libm tgamma per lane) <= 4 ulp, exp2 (libm exp2) <= 1 ulp.
  * erfinv, erfcinv <= 3 ulp: Halley steps on the vectorized erf / erfc / erfcx (<= 2 ulp), and
    the problem is well conditioned except where it is evaluated through the exact 1 - y.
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
import special_fns_accuracy as acc  # noqa: E402
from pymc.distributions.dist_math import i0e, i1e  # noqa: E402

from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

PY = Mode(linker="py", optimizer="fast_compile")   # scipy impls everywhere (C TriGamma is ~1e-9)

ULP = {"i0e": 4, "i1e": 4, "i0": 4, "i1": 4, "ive2": 5, "trigamma": 3, "polygamma2": 8, "polygamma5": 8,
       "gamma": 4, "exp2": 1, "erfinv": 3, "erfcinv": 3}
# polygamma at negative x: polygamma(n, x) has zeros between the poles, where the direct sum of
# terms of both signs (size up to n! / distance-to-pole^(n+1)) cancels; relative error measured
# 1.1e-12 (order 2, x = -14.49999 next to a zero) on 200k points (docs/accuracy.md). psi has the
# same structure and a 2e-13 limit in tests/test_special.py on its grid.
NEG_REL = {"trigamma": 2e-15, "polygamma2": 1e-11, "polygamma5": 1e-11, "gamma": 1e-15}


@pytest.mark.parametrize("name", list(ULP))
def test_accuracy_subset(name):
    rows = acc.measure(name, 10_000, workers=4)
    for r in rows:
        if r["set"].startswith("negative"):
            assert r["max_rel"] <= NEG_REL[name], r
        else:
            assert r["max_ulp"] <= ULP[name], r


def test_bessel_special_values():
    x = pt.dvector("x")
    f = pytensor.function([x], [i0e(x), i1e(x), pt.i0(x), pt.i1(x), pt.ive(2, x)], mode=MOJO_ND)
    inf, nan = np.inf, np.nan
    xs = np.array([0.0, -0.0, inf, -inf, nan, 1e-310, -1e-310, 713.9, -713.9, 714.0, 1e300])
    a0, a1, b0, b1, c2 = f(xs)
    assert a0[0] == 1 and a0[1] == 1 and a0[2] == 0 and a0[3] == 0 and np.isnan(a0[4]) and a0[5] == 1
    assert a1[0] == 0 and a1[2] == 0 and a1[3] == 0 and np.isnan(a1[4])
    assert a1[5] == 5e-311 and a1[6] == -5e-311                         # i1e(x) ~ x/2, subnormal kept
    assert b0[0] == 1 and b0[2] == inf and b0[3] == inf and np.isnan(b0[4]) and b0[9] == inf
    assert b1[2] == inf and b1[3] == -inf and b1[9] == inf and b1[5] == 5e-311
    # I_0(713.9) = 1.648e308 is finite (scipy returns inf); I_1 is odd
    np.testing.assert_allclose(b0[7:9], [1.6481551866951379e+308] * 2, rtol=1e-15)
    assert b1[8] == -b1[7] and np.isfinite(b1[7])
    # exp(-x) I_n(x) -> 1 / sqrt(2 pi x) for large x (scipy's ive gives NaN at 1e300)
    np.testing.assert_allclose([a0[10], a1[10], c2[10]], [1 / np.sqrt(2 * np.pi * 1e300)] * 3, rtol=1e-15)
    assert c2[0] == 0 and c2[2] == 0 and np.isnan(c2[4])


def test_other_special_values():
    x = pt.dvector("x")
    f = pytensor.function([x], [pt.tri_gamma(x), pt.polygamma(2, x), pt.polygamma(3, x), pt.gamma(x),
                                pt.exp2(x), pt.erfinv(x), pt.erfcinv(x)], mode=MOJO_ND)
    inf, nan = np.inf, np.nan
    xs = np.array([0.0, -0.0, -1.0, -2.0, inf, -inf, nan, 1.0, 2.0, 0.5, 1.5, 5e-324, 1e-300])
    tg, p2, p3, gm, e2, ei, eci = f(xs)
    with np.errstate(all="ignore"):
        for got, ref in ((tg, sp.polygamma(1, xs)), (p2, sp.polygamma(2, xs)), (p3, sp.polygamma(3, xs)),
                         (gm, sp.gamma(xs)), (e2, np.exp2(xs)), (ei, sp.erfinv(xs))):
            np.testing.assert_allclose(got, ref, rtol=1e-14)
        # erfcinv: scipy gives -0.0 at 1 and inf at the subnormal 5e-324 (the root is 27.2133)
        ref = sp.erfcinv(xs)
        ref[11] = 27.21329321081295
        np.testing.assert_allclose(eci, ref, rtol=1e-14)


GRAD_CASES = {
    "i0e (PyMC)": (i0e, lambda r: r.uniform(-30, 30, 61)),
    "i0": (pt.i0, lambda r: r.uniform(-30, 30, 61)),
    "i1 (needs Ive order 2)": (pt.i1, lambda r: r.uniform(-30, 30, 61)),
    "ive order 1": (lambda v: pt.ive(1, v), lambda r: r.uniform(-30, 30, 61)),
    "trigamma (needs polygamma 2)": (pt.tri_gamma, lambda r: np.exp(r.uniform(-4, 4, 61))),
    "polygamma 2": (lambda v: pt.polygamma(2, v), lambda r: np.exp(r.uniform(-4, 4, 61))),
    "gamma": (pt.gamma, lambda r: r.uniform(0.05, 20, 61)),
    "exp2": (pt.exp2, lambda r: r.uniform(-50, 50, 61)),
    "erfinv": (pt.erfinv, lambda r: r.uniform(-0.999, 0.999, 61)),
    "erfcinv": (pt.erfcinv, lambda r: r.uniform(0.001, 1.999, 61)),
}


@pytest.mark.parametrize("name", list(GRAD_CASES))
def test_gradients_vs_scipy_backend(name):
    op, gen = GRAD_CASES[name]
    x = pt.dvector("x")
    cost = pt.sum(op(x) * pt.arange(1, 62))
    outs = [cost, pytensor.grad(cost, x)]
    xv = gen(np.random.default_rng(7))
    for a, b in zip(pytensor.function([x], outs, mode=MOJO_ND)(xv), pytensor.function([x], outs, mode=PY)(xv)):
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_ive_needs_constant_integer_order():
    v, x = pt.dvector("v"), pt.dvector("x")
    with pytest.raises(NotImplementedError, match="Ive"):
        pytensor.function([v, x], pt.ive(v, x), mode=MOJO_ND)
    with pytest.raises(NotImplementedError, match="Ive"):
        pytensor.function([x], pt.ive(3, x), mode=MOJO_ND)
    fg = pytensor.function([v, x], pt.ive(v, x)).maker.fgraph
    assert any(s.startswith("Ive[") for s in missing_ops(fg)[1])
    # orders -2..2 (I_-n = I_n), also inside a fused Composite
    f = pytensor.function([x], [pt.ive(-1, x), pt.exp(pt.ive(0, x) * 2 + 1)], mode=MOJO_ND)
    xv = np.linspace(-20, 20, 37)
    a, b = f(xv)
    np.testing.assert_allclose(a, sp.ive(1, xv), rtol=1e-14)
    np.testing.assert_allclose(b, np.exp(sp.ive(0, xv) * 2 + 1), rtol=1e-14)


def test_kernels_are_the_same_under_libm_flag():
    """No libm provides these, so PYTENSOR_MOJO_LIBM=1 keeps the vectorized kernels."""
    code = ("import sys; sys.path.insert(0, '.');"
            "from pytensor_mojo import mojo_math as mm;"
            "print(mm.LIBM, *[mm.call(n, 'W', 'x') for n in ('i0e', 'i1e', 'i0', 'i1', 'trigamma', 'erfinv', 'erfcinv')])")
    env = dict(os.environ, PYTENSOR_MOJO_LIBM="1")
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, env=env, capture_output=True, text=True).stdout
    assert out.split()[0] == "True"
    assert all(s in out for s in ("sive0[", "sive1[", "sbi0[", "sbi1[", "strigamma[", "serfinv[", "serfcinv["))
