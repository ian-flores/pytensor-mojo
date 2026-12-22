"""Regularized incomplete gamma / beta and ScalarLoop (issue #20).

* accuracy subsets of bench/incomplete_accuracy.py (40k points per function there) against
  the 60-digit Decimal references in bench/hiprec_ref.py. Limits are max relative error per
  set, a little above the 40k-point maxima in docs/accuracy.md. Where the result is tiny
  (far tails) the error is about |ln result| eps, as in any exp(log ...) evaluation of the
  prefactor (SciPy shows the same): the sets that reach 1e-250 have the largest limits.
* special values (0, 1, inf, NaN, out of domain) as SciPy;
* gradients: PyTensor builds d/da and d/db from ScalarLoop ops (series and continued
  fractions); they must match the Python backend (SciPy values, Python loops) at rtol 1e-12
  (looser where PyTensor's own algorithm is only that accurate, see the tests);
* ScalarLoop itself on hand-built loops: per-lane step counts, early exit, n_steps <= 0.
"""
import pathlib
import sys

import numpy as np
import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
import pytest
import scipy.special as sp
from pytensor.compile.mode import Mode
from pytensor.scalar.loop import ScalarLoop
from pytensor.tensor.elemwise import Elemwise

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import incomplete_accuracy as acc  # noqa: E402

from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

PY = Mode(linker="py", optimizer="fast_compile")

# max relative error per point set (keys: start of the set label)
REL = {
    "gammainc": {"a in (1e-3, 1e3)": 4e-13, "tails": 5e-14, "x <= 1.1": 5e-15, "tiny a": 5e-15,
                 "a in (7, 200)": 1e-14, "large a": 2e-14},
    "gammaincc": {"a in (1e-3, 1e3)": 4e-13, "tails": 3e-13, "x <= 1.1": 1e-14, "tiny a": 2e-14,
                  "a in (7, 200)": 1e-14, "large a": 2e-14},
    "betainc": {"a, b in (0.1, 100)": 5e-14, "small a or b": 1e-14, "one small, one large": 1e-14,
                "a, b in (7, 1e4)": 1e-13, "tails": 5e-14},
}

@pytest.mark.parametrize("name", list(REL))
def test_accuracy_subset(name):
    rows = acc.measure(name, 1500, workers=4)
    for r in rows:
        lim = next(v for k, v in REL[name].items() if r["set"].startswith(k))
        assert r["max_rel"] <= lim, r


def test_special_values():
    a, x, b = pt.dvectors("a", "x", "b")
    f = pytensor.function([a, x], [pt.gammainc(a, x), pt.gammaincc(a, x)], mode=MOJO_ND)
    inf, nan = np.inf, np.nan
    av = np.array([0, 0, 1, inf, inf, 1, -1, 1, 0, nan, 1, 2.5, 1e-300, 1e300, 3.0])
    xv = np.array([0, 1, 0, 1, inf, inf, 1, -1, inf, 1, nan, 2.5, 1e-300, 1e300, 1e-300])
    P, Q = f(av, xv)
    with np.errstate(all="ignore"):
        refP, refQ = sp.gammainc(av, xv), sp.gammaincc(av, xv)
        np.testing.assert_allclose(P, refP, rtol=1e-14)
        np.testing.assert_allclose(Q, refQ, rtol=1e-14)
    g = pytensor.function([a, b, x], pt.betainc(a, b, x), mode=MOJO_ND)
    A = np.array([0, 1, 0, 0, 1, 1, 0, inf, 1, 1, -1, 2, 2, nan, 2, 1e-300, 3.0, 1e5])
    B = np.array([1, 0, 0, 1, 0, 0, 1, 1, inf, 1, 2, 3, 3, 1, 3, 1.0, 1e-300, 1e5])
    X = np.array([.5, .5, .5, 0, 1, 0, 1, .5, .5, -.1, .5, 0, 1, .5, 1.5, .5, .5, .5])
    with np.errstate(all="ignore"):
        np.testing.assert_allclose(g(A, B, X), sp.betainc(A, B, X), rtol=1e-14)


def test_large_gamma_and_beta():
    """70-digit quadrature of the original densities, rescaled by their std.
    Integrate the smaller tail starting at x, over [0, 1, 5, 16, 50] standard
    deviations away from the mean. Divide by the density at x before quadrature
    to resolve the smallest tails. Evaluate at the exact binary64 inputs.
    """
    a, b, x = pt.dvectors("a", "b", "x")
    gamma = pytensor.function([a, x], [pt.gammainc(a, x), pt.gammaincc(a, x)], mode=MOJO_ND)
    # a, x, P, Q. Include the switch at 1e7, slowly converging central
    # regions, both tails and an input whose width is smaller than one ulp.
    av, xv, p, q = np.array([
        (1e7, 1e7, 0.5000420522087237, 0.4999579477912763),
        (1e7, 10100000, 1.0, 2.455322949189105e-218),
        (1e7, 9950000, 8.54635416912509e-57, 1.0),
        (1e10, 9999900000, 0.1586552539274242, 0.8413447460725758),
        (1e14, 1e14 + 2e7, 0.9772498626527244, 0.022750137347275587),
        (1e16, 1e16 + 8e8, 0.9999999999999993, 6.22097118404947e-16),
        (1e20, 1e20 - 4e10, 3.167129658311009e-05, 0.9999683287034169),
        (1e300, 1e300, 0.5, 0.5),
        (1e300, np.nextafter(1e300, 0), 0, 1),
        (1e300, np.nextafter(1e300, np.inf), 1, 0),
    ]).T
    P, Q = gamma(av, xv)
    for actual, expected in [(P, p), (Q, q)]:
        np.testing.assert_allclose(actual, expected, rtol=5e-13)
        normal = expected > 1e-12
        np.testing.assert_allclose(actual[normal], expected[normal], rtol=4e-15)
    np.testing.assert_allclose(P + Q, 1.0, rtol=2e-16)

    beta = pytensor.function([a, b, x], pt.betainc(a, b, x), mode=MOJO_ND)
    # a, b, x, I_x. In particular, binary64 1/3 is below the mean at 1:2.
    av, bv, xv, expected = np.array([
        (1e7, 5e8, 0.0194, 2.9325811961940007e-253),
        (5e8, 1e7, 0.9804, 0.8992980877477762),
        (3e12, 1e12, 0.75, 0.4999999232235223),
        (1e14, 2e14, 1 / 3, 0.5000000051576879),
        (1e16, 2e16, 1 / 3, 0.4999999978306029),
        (1e20, 2e20, 1 / 3, 0.49999972877654963),
        (1e10, 1e20, 1e-10, 0.5000053192318585),
        (1e12, 1e12, 0.49999, 2.6979325878091117e-176),
        (1e20, 1e14, 0.999999000001, 0.4998010044320585),
        (1e7, 1e18, 1e-11, 0.5000420648243092),
        (1e308, 1e308, 0.5, 0.5),
        (1e308, 1e308, np.nextafter(0.5, 0), 0),
        (1e308, 1e308, np.nextafter(0.5, 1), 1),
    ]).T
    actual = beta(av, bv, xv)
    np.testing.assert_allclose(actual, expected, rtol=5e-13)
    normal = expected > 1e-12
    np.testing.assert_allclose(actual[normal], expected[normal], rtol=4e-15)


def test_complement_relations():
    """P + Q = 1 and I_x(a, b) + I_(1-x)(b, a) = 1 to a few ulp (the two terms of the beta
    pair take different paths: both continued fractions, or series and fraction)."""
    rng = np.random.default_rng(3)
    a = np.exp(rng.uniform(-3, 5, 400))
    x = a * np.exp(rng.uniform(-1, 1, 400))
    av, xv = pt.dvectors("a", "x")
    P, Q = pytensor.function([av, xv], [pt.gammainc(av, xv), pt.gammaincc(av, xv)], mode=MOJO_ND)(a, x)
    np.testing.assert_allclose(P + Q, 1.0, rtol=1e-15)
    b = np.exp(rng.uniform(-3, 5, 400))
    u = rng.uniform(0, 1, 400)
    bv = pt.dvector("b")
    f = pytensor.function([av, bv, xv], [pt.betainc(av, bv, xv), pt.betainc(bv, av, 1 - xv)], mode=MOJO_ND)
    i1, i2 = f(a, b, u)
    np.testing.assert_allclose(i1 + i2, 1.0, rtol=4e-15)


def _grad_case(kind, rng, n=61):
    if kind == "gamma moderate":
        a = np.exp(rng.uniform(-3, 4, n))
        return a, a * np.exp(rng.uniform(-2, 2, n))
    if kind == "gamma large a":
        a = np.exp(rng.uniform(4, 8, n))
        return a, a + 3 * np.sqrt(a) * rng.uniform(-1, 1, n)
    if kind == "gamma small x":
        return np.exp(rng.uniform(-5, 1, n)), rng.uniform(1e-3, 1.1, n)
    raise KeyError(kind)


@pytest.mark.parametrize("fn", ["gammainc", "gammaincc"])
@pytest.mark.parametrize("kind", ["gamma moderate", "gamma large a", "gamma small x"])
def test_gamma_gradients_vs_python_backend(fn, kind):
    a, x = pt.dvectors("a", "x")
    n = 61
    cost = pt.sum(getattr(pt, fn)(a, x) * pt.arange(1, n + 1))
    outs = [cost, *pytensor.grad(cost, [a, x])]
    av, xv = _grad_case(kind, np.random.default_rng(11), n)
    got = pytensor.function([a, x], outs, mode=MOJO_ND)(av, xv)
    ref = pytensor.function([a, x], outs, mode=PY)(av, xv)
    # d/da = prefactor (s (log x - psi(a + 1)) + ds) cancels for large a: there both backends
    # are ~1e-12 from a 80-digit finite difference (checked at a = 1432, 2424), so the last
    # digits differ with the psi / gammaln / exp implementations
    rtol = 2e-11 if kind == "gamma large a" else 1e-12
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=rtol, atol=1e-300)


@pytest.mark.parametrize("kind", ["moderate", "small", "large", "flipped"])
def test_beta_gradients_vs_python_backend(kind):
    a, b, x = pt.dvectors("a", "b", "x")
    n = 61
    rng = np.random.default_rng(12)
    if kind == "moderate":
        av, bv, xv = np.exp(rng.uniform(-1, 3, n)), np.exp(rng.uniform(-1, 3, n)), rng.uniform(0.01, 0.99, n)
    elif kind == "small":
        av, bv, xv = np.exp(rng.uniform(-4, 0, n)), np.exp(rng.uniform(-4, 0, n)), rng.uniform(0.01, 0.99, n)
    elif kind == "large":
        av, bv = np.exp(rng.uniform(3, 6, n)), np.exp(rng.uniform(3, 6, n))
        m = av / (av + bv)
        xv = np.clip(m + 2 * np.sqrt(m * (1 - m) / (av + bv)) * rng.uniform(-1, 1, n), 1e-6, 1 - 1e-6)
    else:   # x above the mean: PyTensor's gradient swaps (a, b, x) -> (b, a, 1 - x)
        av, bv = np.exp(rng.uniform(-1, 2, n)), np.exp(rng.uniform(1, 3, n))
        xv = np.minimum(av / (av + bv) * rng.uniform(1.2, 3, n), 0.99)
    cost = pt.sum(pt.betainc(a, b, x) * pt.arange(1, n + 1))
    outs = [cost, *pytensor.grad(cost, [a, b, x])]
    got = pytensor.function([a, b, x], outs, mode=MOJO_ND)(av, bv, xv)
    ref = pytensor.function([a, b, x], outs, mode=PY)(av, bv, xv)
    # PyTensor's betainc_grad loop stops at a relative change of 1e-12, so ulp-level differences
    # in its inputs (psi, gammaln, exp) can move the stopping step: compare at 1e-10
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=1e-10, atol=1e-300)


def _loop_op(until):
    """x_{k+1} = x_k * c, counter k; with ``until``: stop once x_k >= 100."""
    x0, k0, c = ps.float64(), ps.int32(), ps.float64()
    x1 = x0 * c
    k1 = (k0 + 1).astype("int32")
    return ScalarLoop(init=[x0, k0], update=[x1, k1], constant=[c],
                      until=(x1 >= 100) if until else None)


@pytest.mark.parametrize("until", [False, True])
def test_scalar_loop_semantics(until):
    """Per-lane step counts (including <= 0), early exit per lane, outputs as ScalarLoop.perform."""
    op = Elemwise(_loop_op(until))
    nf, x0, c = pt.dvectors("nf", "x0", "c")
    n = pt.cast(nf, "int32")            # int32 step counts, stored in float64 lanes
    k0 = pt.zeros_like(n)
    outs = [pt.cast(o, "float64") for o in op(n, x0, k0, c)]   # graph outputs are float64
    rng = np.random.default_rng(5)
    m = 37                              # SIMD body + scalar tail
    # a for-loop must not get a negative count (ScalarLoop.perform raises); while-loops may
    nv = rng.integers(-2 if until else 0, 30, m).astype("float64")
    xv, cv = rng.uniform(0.5, 2, m), rng.uniform(1.0, 1.5, m)
    got = pytensor.function([nf, x0, c], outs, mode=MOJO_ND)(nv, xv, cv)
    ref = pytensor.function([nf, x0, c], outs, mode=PY)(nv, xv, cv)
    for g, r in zip(got, ref):
        np.testing.assert_array_equal(np.asarray(g, dtype=float), np.asarray(r, dtype=float))
    if until:
        assert (got[2][nv <= 0] == 0).all()     # no step taken: until is False (perform, C code)
        assert (nv <= 0).any() and (got[2] == 1).any() and (got[2][nv > 0] == 0).any()


def test_missing_ops_lists_only_the_inverses():
    a, x = pt.dvectors("a", "x")
    fg = pytensor.function([a, x], [pt.gammaincinv(a, x), pt.gammaincc(a, x),
                                    pytensor.grad(pt.sum(pt.betainc(a, a, x)), a)]).maker.fgraph
    assert missing_ops(fg)[1] == ["GammaIncInv"]
