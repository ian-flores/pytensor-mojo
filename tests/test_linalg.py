"""Linear-algebra ops (Phase 9, pytensor_mojo/ndcodegen_ext.py) vs the C backend, plus gradients.

Cholesky, SolveTriangular, ExtractDiag, AllocDiag, N-d advanced indexing, OpFromGraph and the
scalar Clip, at rtol 1e-12 (values and gradients). "Ill-conditioned" here has two meanings:

- badly scaled (D C D with D spanning 8 orders of magnitude, cond up to 1e16): the Cholesky
  factor is D L_C and is computed to full relative accuracy by any Cholesky, so the 1e-12
  comparison with LAPACK still applies;
- intrinsically ill-conditioned (a GP kernel matrix with jitter, cond about 1e7): the factor
  is determined only to about cond * eps, so two correct implementations differ by more than
  1e-12. Those cases are checked against a 50-digit Decimal reference instead: backward error
  at the eps level and forward error at the same level as LAPACK's.

Model-level checks against PyMC are in tests/test_linalg_models.py.
"""
import pathlib
import sys
from decimal import Decimal, getcontext

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.linalg as sl

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(11)
EPS = np.finfo(float).eps


def same_as_c(ins, outs, vals, rtol=1e-12, atol=1e-13):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    assert missing_ops(f.maker.fgraph) == ([], [])
    got, ref = f(*vals), g(*vals)
    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    return f, got


def _ops_in(f):
    return {type(n.op).__name__ for n in f.maker.fgraph.apply_nodes}


def spd(n, scale_decades=0.0, seed=0):
    r = np.random.default_rng(seed)
    A = r.normal(size=(n, n))
    S = A @ A.T / n + np.eye(n)
    if scale_decades:
        d = np.logspace(-scale_decades / 2, scale_decades / 2, n)
        S = d[:, None] * S * d[None, :]
    return S


def tri(n, lower=True, seed=0, scale_decades=0.0):
    r = np.random.default_rng(seed)
    T = r.normal(size=(n, n)) * 0.3 / np.sqrt(n)
    T[np.diag_indices(n)] = r.uniform(1.0, 2.0, n)
    if scale_decades:
        T *= np.logspace(-scale_decades / 2, scale_decades / 2, n)[:, None]
    return np.tril(T) if lower else np.triu(T)


# ------------------------------------------------------------------ Cholesky
@pytest.mark.parametrize("n", [1, 3, 30, 100])
def test_cholesky_values_lower_and_upper(n):
    x = pt.dmatrix("x", shape=(n, n))
    S, Sbad = spd(n, seed=n), spd(n, scale_decades=8, seed=n + 1)
    f, (lo, up) = same_as_c([x], [pt.linalg.cholesky(x) * 1.0, pt.linalg.cholesky(x, lower=False) * 1.0], [S])
    assert "Cholesky" in _ops_in(f) or n == 1   # 1x1 is rewritten to sqrt
    np.testing.assert_allclose(lo @ lo.T, S, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(up, lo.T, rtol=0, atol=0)
    if n > 1:
        print(f"badly scaled: cond {np.linalg.cond(Sbad):.1e}")
        same_as_c([x], [pt.linalg.cholesky(x) * 1.0, pt.linalg.cholesky(x, lower=False) * 1.0], [Sbad],
                  atol=0)


def test_cholesky_reads_one_triangle_only():
    n = 6
    x = pt.dmatrix("x", shape=(n, n))
    S = spd(n, seed=3)
    junk = rng.normal(size=(n, n)) * 100
    lo_in = np.tril(S) + np.triu(junk, 1)   # garbage above the diagonal
    up_in = np.triu(S) + np.tril(junk, -1)  # garbage below
    f = pytensor.function([x], [pt.linalg.cholesky(x) * 1.0, pt.linalg.cholesky(x, lower=False) * 1.0], mode=MOJO_ND)
    g = pytensor.function([x], [pt.linalg.cholesky(x) * 1.0, pt.linalg.cholesky(x, lower=False) * 1.0])
    np.testing.assert_allclose(f(lo_in)[0], g(lo_in)[0], rtol=1e-12, atol=0)
    np.testing.assert_allclose(f(up_in)[1], g(up_in)[1], rtol=1e-12, atol=0)


@pytest.mark.parametrize("case", ["indefinite", "zero_pivot", "nan_diagonal", "semidefinite"])
def test_cholesky_not_positive_definite_is_nan_like_c(case):
    n = 4
    S = spd(n, seed=5)
    if case == "indefinite":
        S[2, 2] = -1.0
    elif case == "zero_pivot":
        S = np.diag([1.0, 0.0, 2.0, 3.0])
    elif case == "nan_diagonal":
        S[1, 1] = np.nan
    else:
        v = rng.normal(size=(n, 2))
        S = v @ v.T          # rank 2
        S[3, 3] -= 1e-3      # make the last pivot clearly negative
    x = pt.dmatrix("x", shape=(n, n))
    f = pytensor.function([x], pt.linalg.cholesky(x) * 1.0, mode=MOJO_ND)
    g = pytensor.function([x], pt.linalg.cholesky(x) * 1.0)
    a, b = f(S), g(S)
    if case == "nan_diagonal":
        # LAPACK's dpotrf only reports a pivot that is <= 0. Accelerate also reports a NaN
        # pivot (so PyTensor returns all NaN); OpenBLAS does not, and returns a factor with
        # NaN from that column on. We return all NaN on every platform.
        assert np.isnan(b).any(), "C backend contract changed"
    else:
        assert np.isnan(b).all(), "C backend contract changed"
    assert np.isnan(a).all()


@pytest.mark.parametrize("n,decades", [(1, 0), (5, 0), (30, 0), (10, 8)])
def test_cholesky_gradient(n, decades):
    x = pt.dmatrix("x", shape=(n, n))
    S = spd(n, scale_decades=decades, seed=7 + n)
    W = pt.constant(rng.normal(size=(n, n)))
    L = pt.linalg.cholesky(x)
    lp = pt.sum(W * L) + 2.0 * pt.sum(pt.log(pt.diagonal(L)))   # + log det
    for lower in (True, False):
        Lu = pt.linalg.cholesky(x, lower=lower)
        lpu = pt.sum(W * Lu) + 2.0 * pt.sum(pt.log(pt.diagonal(Lu)))
        f, _ = same_as_c([x], [lpu, pytensor.grad(lpu, x)], [S], atol=1e-13 * max(1.0, np.abs(S).max() ** -1))
        assert {"Cholesky", "SolveTriangular", "AllocDiag", "ExtractDiag"} <= _ops_in(f) or n == 1
    _ = lp


def _dec_cholesky(A):
    getcontext().prec = 50
    n = A.shape[0]
    L = [[Decimal(0)] * n for _ in range(n)]
    for j in range(n):
        s = Decimal(A[j, j]) - sum((L[j][k] ** 2 for k in range(j)), Decimal(0))
        L[j][j] = s.sqrt()
        for i in range(j + 1, n):
            L[i][j] = (Decimal(A[i, j]) - sum((L[i][k] * L[j][k] for k in range(j)), Decimal(0))) / L[j][j]
    return np.array([[float(v) for v in r] for r in L])


@pytest.mark.parametrize("ell,jitter", [(1.0, 1e-6), (2.0, 1e-6), (1.0, 1e-8)])
def test_cholesky_ill_conditioned_gp_kernel_vs_high_precision(ell, jitter):
    """cond(K) 1e7 to 1e9: compare backward and forward error with LAPACK's, not bit patterns."""
    N = 30
    X = np.sort(np.random.default_rng(3).uniform(0, 10, N))
    K = np.exp(-0.5 * (X[:, None] - X[None, :]) ** 2 / ell ** 2) + jitter * np.eye(N)
    x = pt.dmatrix("x", shape=(N, N))
    Lm = pytensor.function([x], pt.linalg.cholesky(x) * 1.0, mode=MOJO_ND)(K)
    Ll = sl.cholesky(K, lower=True)
    Le = _dec_cholesky(K)
    back = np.abs(Lm @ Lm.T - K).max() / np.abs(K).max()
    fwd_m, fwd_l = (np.abs(L - Le).max() / np.abs(Le).max() for L in (Lm, Ll))
    print(f"cond {np.linalg.cond(K):.1e} backward {back:.1e} forward mojo {fwd_m:.1e} lapack {fwd_l:.1e}")
    assert back < 4 * N * EPS
    assert fwd_m < 10 * max(fwd_l, N * EPS)
    assert fwd_m < N * EPS * np.linalg.cond(K)


# ------------------------------------------------------------------ SolveTriangular
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("unit", [False, True])
def test_solve_triangular_values(lower, unit):
    n, m = 23, 5
    A = pt.dmatrix("A", shape=(n, n))
    B = pt.dmatrix("B", shape=(n, m))
    b = pt.dvector("b", shape=(n,))
    T = tri(n, lower, seed=1)
    outs = [pt.linalg.solve_triangular(A, B, lower=lower, unit_diagonal=unit) * 1.0,
            pt.linalg.solve_triangular(A, b, lower=lower, unit_diagonal=unit) * 1.0,
            pt.linalg.solve_triangular(A, B, lower=lower, trans=1, unit_diagonal=unit) * 1.0,
            pt.linalg.solve_triangular(A, B[:, 2:3], lower=lower, unit_diagonal=unit) * 1.0,
            pt.linalg.solve_triangular(A, B.T[:4].T, lower=lower, unit_diagonal=unit) * 1.0]
    # junk in the unused triangle must not be read
    Tj = T + (np.triu if lower else np.tril)(rng.normal(size=(n, n)) * 50, 1 if lower else -1)
    f, _ = same_as_c([A, B, b], outs, [Tj, rng.normal(size=(n, m)), rng.normal(size=n)])
    assert "SolveTriangular" in _ops_in(f)
    Ts = tri(n, lower, seed=2, scale_decades=8)   # badly scaled rows
    same_as_c([A, B, b], outs[:2], [Ts, rng.normal(size=(n, m)), rng.normal(size=n)], atol=0)


@pytest.mark.parametrize("m", [1, 7, 8, 9, 40])
def test_solve_triangular_simd_widths(m):
    """The row update runs W lanes at a time plus a tail: every width gives the same answer."""
    n = 12
    A, B = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, m))
    same_as_c([A, B], [pt.linalg.solve_triangular(A, B, lower=True) * 1.0,
                       pt.linalg.solve_triangular(A.T, B, lower=False) * 1.0],
              [tri(n, True, seed=m), rng.normal(size=(n, m))])


def test_solve_triangular_zero_pivot_is_nan_like_c():
    n = 5
    T = tri(n, True, seed=4)
    T[2, 2] = 0.0
    A, b = pt.dmatrix("A", shape=(n, n)), pt.dvector("b", shape=(n,))
    out = pt.linalg.solve_triangular(A, b, lower=True) * 1.0
    a = pytensor.function([A, b], out, mode=MOJO_ND)(T, np.ones(n))
    r = pytensor.function([A, b], out)(T, np.ones(n))
    assert np.isnan(r).all(), "C backend contract changed"
    assert np.isnan(a).all()
    # with a unit diagonal the zero is never read
    out = pt.linalg.solve_triangular(A, b, lower=True, unit_diagonal=True) * 1.0
    same_as_c([A, b], [out], [T, np.ones(n)])


@pytest.mark.parametrize("lower", [True, False])
def test_solve_triangular_gradients(lower):
    n, m = 9, 3
    A, B = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, m))
    W = pt.constant(rng.normal(size=(n, m)))
    for bndim in (1, 2):
        rhs = B if bndim == 2 else B[:, 0]
        x = pt.linalg.solve_triangular(A, rhs, lower=lower)
        lp = pt.sum((W if bndim == 2 else W[:, 0]) * x) + pt.sum(x ** 2)
        same_as_c([A, B], [lp, *pytensor.grad(lp, [A, B])], [tri(n, lower, seed=9), rng.normal(size=(n, m))])


# ------------------------------------------------------------------ diagonals
def test_extract_and_alloc_diag():
    M = pt.dmatrix("M", shape=(5, 7))
    T3 = pt.tensor3("T3", shape=(2, 4, 3), dtype="float64")
    v = pt.dvector("v", shape=(4,))
    outs = [pt.diagonal(M) * 1.0, pt.diagonal(M, 2) * 1.0, pt.diagonal(M, -3) * 1.0,
            pt.diagonal(T3, axis1=1, axis2=2) * 1.0, pt.diagonal(T3, 1, axis1=0, axis2=2) * 1.0,
            pt.diag(v) * 1.0, pt.diag(v, 2) * 1.0, pt.diag(v, -1) * 1.0,
            pt.diag(pt.diagonal(M[:4, :4]) * v)]
    f, _ = same_as_c([M, T3, v], outs, [rng.normal(size=(5, 7)), rng.normal(size=(2, 4, 3)), rng.normal(size=4)])
    assert "ExtractDiag" in _ops_in(f)
    # diag(v) of an input is rewritten to a set_subtensor; AllocDiag itself shows up in the
    # Cholesky gradient (test_cholesky_gradient)
    lp = pt.sum(pt.diag(v * 2) * pt.exp(M[:4, :4])) + pt.sum(pt.diagonal(M, 1) ** 2) + pt.sum(pt.diagonal(M) ** 3)
    same_as_c([M, v], [lp, *pytensor.grad(lp, [M, v])], [rng.normal(size=(5, 7)), rng.normal(size=4)])


# ------------------------------------------------------------------ advanced indexing (N-d)
def test_advanced_indexing_nd():
    M = pt.dmatrix("M", shape=(4, 4))
    T3 = pt.tensor3("T3", shape=(2, 3, 3), dtype="float64")
    y = pt.dvector("y", shape=(6,))
    r, c = np.tril_indices(3)
    i4 = np.array([0, 2, 3, 1, 2])
    d3 = np.arange(3)
    outs = [M[i4] * 1.0, M[i4, i4[::-1]] * 1.0, M[:, i4] * 1.0,
            pt.set_subtensor(pt.zeros((3, 3))[r, c], y),        # fill_triangular
            pt.inc_subtensor(M[i4, i4], 1.5), pt.set_subtensor(M[d3, d3], y[:3]),
            pt.set_subtensor(T3[:, d3, d3], T3[:, 0, :] * 2), pt.inc_subtensor(T3[:, d3, d3], 1.0),
            pt.set_subtensor(y[np.array([0, 2, 5])], 7.0)]
    f, _ = same_as_c([M, T3, y], outs, [rng.normal(size=(4, 4)), rng.normal(size=(2, 3, 3)), rng.normal(size=6)])
    assert "AdvancedSetSubtensor" in {str(n.op).split("{")[0] for n in f.maker.fgraph.apply_nodes}


def test_advanced_indexing_runtime_negative_indices_and_gradient():
    M = pt.dmatrix("M", shape=(4, 5))
    idx, jdx = pt.lvector("idx", shape=(3,)), pt.lvector("jdx", shape=(3,))
    outs = [M[idx] * 1.0, M[idx, jdx] * 1.0, pt.set_subtensor(M[idx, jdx], -1.0), pt.inc_subtensor(M[:, jdx], 2.0)]
    same_as_c([M, idx, jdx], outs, [rng.normal(size=(4, 5)), np.array([-1, 0, 2]), np.array([4, -5, 1])])
    lp = pt.sum(M[idx, jdx] ** 2) + pt.sum(pt.exp(M[idx]))
    same_as_c([M, idx, jdx], [lp, pytensor.grad(lp, M)], [rng.normal(size=(4, 5)), np.array([3, -4, 1]),
                                                          np.array([0, -1, 2])])


# ------------------------------------------------------------------ OpFromGraph, Clip
def test_opfromgraph_inlined():
    from pytensor.compile.builders import OpFromGraph
    a, b = pt.dmatrix("a"), pt.dvector("b")
    ofg = OpFromGraph([a, b], [pt.diagonal(a) * b + pt.exp(b)], inline=False)
    M, v = pt.dmatrix("M", shape=(3, 3)), pt.dvector("v", shape=(3,))
    f, _ = same_as_c([M, v], [ofg(M, v) * 2.0, ofg(M * 2, v + 1)], [rng.normal(size=(3, 3)), rng.normal(size=3)])
    assert "OpFromGraph" in _ops_in(f)


def test_opfromgraph_with_array_constant_is_reported_missing():
    from pytensor.compile.builders import OpFromGraph
    a = pt.dvector("a")
    ofg = OpFromGraph([a], [a * pt.constant(np.arange(3.0))], inline=False)
    v = pt.dvector("v", shape=(3,))
    fg = pytensor.function([v], ofg(v) * 2.0).maker.fgraph
    assert "OpFromGraph" in missing_ops(fg)[0]


def test_clip():
    x = pt.dvector("x", shape=(13,))
    lo, hi = pt.dscalar("lo"), pt.dscalar("hi")
    xv = np.concatenate([rng.normal(size=12) * 3, [np.nan]])
    out = pt.clip(x, lo, hi) * 1.0
    f = pytensor.function([x, lo, hi], out, mode=MOJO_ND)
    g = pytensor.function([x, lo, hi], out)
    np.testing.assert_array_equal(f(xv, -1.0, 2.0), g(xv, -1.0, 2.0))
    lp = pt.sum(pt.clip(x[:12], lo, hi) ** 2)
    same_as_c([x, lo, hi], [lp, *pytensor.grad(lp, [x, lo, hi])], [xv, -1.0, 2.0])


# ------------------------------------------------------------------ composite graphs
def test_mvnormal_logp_with_computed_cholesky():
    import pymc as pm
    n, k = 20, 4
    data = rng.normal(size=(n, k))
    L0 = pt.dmatrix("L0", shape=(k, k))
    mu = pt.dvector("mu", shape=(k,))
    cov = pt.dot(L0, L0.T) + pt.eye(k)
    lp = pm.logp(pm.MvNormal.dist(mu=mu, cov=cov), data).sum()
    f, _ = same_as_c([L0, mu], [lp, *pytensor.grad(lp, [L0, mu])], [rng.normal(size=(k, k)), rng.normal(size=k)])
    assert "Cholesky" in _ops_in(f)
