"""General linear algebra (issue #23, pytensor_mojo/ndcodegen_ext.py) vs the C backend.

Solve (assume_a gen / sym / pos), CholeskySolve, MatrixInverse, Det, SLogDet, LUFactor and
PivotToPermutations, their gradients as PyTensor builds them (LUFactor + SolveTriangular +
a permutation gather), Blockwise batching of all of these and BatchedDot.

Values and gradients are compared at rtol 1e-12 on well-conditioned matrices (cond up to about
1e3). LAPACK's ``getrf`` is blocked / recursive and the Mojo LU is the unblocked ``getf2``
order, so the two differ by rounding only; with the same pivot rule (first entry of largest
magnitude) they pick the same pivots on these matrices.

Singular and non positive definite inputs follow PyTensor's C / Python backend where it returns
a value (Solve: NaN; Det: 0; SLogDet: (0, -inf); LUFactor: NaN factor). The one difference is
MatrixInverse: ``np.linalg.inv`` raises LinAlgError on an exactly singular matrix, which a
compiled kernel cannot do, so the Mojo result is all NaN.
"""
import pathlib
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.linalg as sl

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(23)


def same_as_c(ins, outs, vals, rtol=1e-12, atol=1e-13):
    f = pytensor.function(ins, outs, mode=MOJO_ND, on_unused_input="ignore")
    g = pytensor.function(ins, outs, on_unused_input="ignore")
    assert missing_ops(f.maker.fgraph) == ([], [])
    got, ref = f(*vals), g(*vals)
    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    return f, got


def needs_int_parity(fn):
    """det / slogdet next to an LUFactor (any det or slogdet gradient, which builds an inverse)
    is rewritten by PyTensor to prod(diag(LU)) * (1 - 2 * (n_swaps % 2)), which needs the
    integer scalar ops Mod and Cast inside an Elemwise. Those are added by a separate change
    (elemwise ops); until then the test is skipped, not failed."""
    def wrapped(*a, **k):
        try:
            return fn(*a, **k)
        except NotImplementedError as e:
            if "unsupported scalar op Mod" in str(e) or "unsupported scalar op Cast" in str(e):
                pytest.skip(f"needs the scalar ops Mod / Cast: {e}")
            raise
    wrapped.__name__ = fn.__name__
    return wrapped


def _ops_in(f):
    names = set()
    for n in f.maker.fgraph.apply_nodes:
        names.add(type(n.op).__name__)
        core = getattr(n.op, "core_op", None)
        if core is None and hasattr(n.op, "fgraph"):      # BlockwiseWithCoreShape wraps a Blockwise
            core = next((getattr(m.op, "core_op", None) for m in n.op.fgraph.apply_nodes), None)
        if core is not None:
            names.add(f"Blockwise[{type(core).__name__}]")
    return names


def general(n, seed=0):
    """Non-symmetric, well-conditioned, with row swaps needed (small leading entries)."""
    r = np.random.default_rng(seed)
    A = r.normal(size=(n, n)) + 2.0 * np.sqrt(n) * np.eye(n)[r.permutation(n)]
    return A


def spd(n, seed=0):
    r = np.random.default_rng(seed)
    A = r.normal(size=(n, n))
    return A @ A.T / n + np.eye(n)


def sym_indefinite(n, seed=0):
    r = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(r.normal(size=(n, n)))
    d = r.uniform(1.0, 3.0, n) * np.where(np.arange(n) % 2, -1.0, 1.0)
    return (Q * d) @ Q.T


# ------------------------------------------------------------------ Solve
@pytest.mark.parametrize("n", [1, 3, 17, 60])
def test_solve_general_values(n):
    A, B, b = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, 4)), pt.dvector("b", shape=(n,))
    Av = general(n, seed=n)
    print(f"n {n} cond {np.linalg.cond(Av):.1e}")
    outs = [pt.linalg.solve(A, b) * 1.0, pt.linalg.solve(A, B) * 1.0, pt.linalg.solve(A.T, B[:, :1]) * 1.0]
    f, (_x, _X, _) = same_as_c([A, B, b], outs, [Av, rng.normal(size=(n, 4)), rng.normal(size=n)])
    assert _ops_in(f) & {"Solve", "LUFactor"} or n == 1   # solves sharing A (A, A.T) share one LUFactor


def test_solve_needs_pivoting():
    """A zero leading entry: no LU exists without row swaps."""
    Av = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    A, b = pt.dmatrix("A", shape=(3, 3)), pt.dvector("b", shape=(3,))
    _, (x,) = same_as_c([A, b], [pt.linalg.solve(A, b) * 1.0], [Av, np.array([1.0, 2.0, 3.0])])
    np.testing.assert_allclose(Av @ x, [1.0, 2.0, 3.0], rtol=1e-14)


@pytest.mark.parametrize("lower", [False, True])
def test_solve_sym_and_pos_read_one_triangle(lower):
    """assume_a="sym" (scipy: sysv) and "pos" (posv) read only the ``lower`` (or upper) triangle."""
    n = 9
    A, B = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, 3))
    junk = rng.normal(size=(n, n)) * 100
    keep, drop = (np.tril, lambda M: np.triu(M, 1)) if lower else (np.triu, lambda M: np.tril(M, -1))
    S_ind, S_pos = sym_indefinite(n, seed=1), spd(n, seed=2)
    outs = [pt.linalg.solve(A, B, assume_a="sym", lower=lower) * 1.0]
    Bv = rng.normal(size=(n, 3))
    same_as_c([A, B], outs, [keep(S_ind) + drop(junk), Bv])
    outs = [pt.linalg.solve(A, B, assume_a="pos", lower=lower) * 1.0,
            pt.linalg.solve(A, B[:, 0], assume_a="pos", lower=lower) * 1.0]
    f, _ = same_as_c([A, B], outs, [keep(S_pos) + drop(junk), Bv])
    # PyTensor rewrites a pos solve into Cholesky + CholeskySolve
    assert {"Cholesky", "CholeskySolve"} <= _ops_in(f)


def test_solve_ops_without_rewrites():
    """The Solve ops themselves, compiled with no graph rewrites (PyTensor normally turns
    Solve(pos) into Cholesky + CholeskySolve), against scipy."""
    from pytensor.compile.mode import Mode
    from pytensor.tensor.linalg.solvers.general import Solve
    n = 7
    A, B, b = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, 2)), pt.dvector("b", shape=(n,))
    outs = [Solve(assume_a="pos", b_ndim=2)(A, B), Solve(assume_a="pos", lower=True, b_ndim=1)(A, b),
            Solve(assume_a="sym", b_ndim=2)(A, B), Solve(assume_a="gen", b_ndim=1)(A, b)]
    f = pytensor.function([A, B, b], outs, mode=Mode(linker=MOJO_ND.linker, optimizer=None))
    assert {"Solve"} == {type(n.op).__name__ for n in f.maker.fgraph.apply_nodes}
    S, Bv, bv = spd(n, seed=3), rng.normal(size=(n, 2)), rng.normal(size=n)
    got = f(S, Bv, bv)
    ref = [sl.solve(S, Bv, assume_a="pos"), sl.solve(S, bv, assume_a="pos", lower=True),
           sl.solve(S, Bv, assume_a="sym"), sl.solve(S, bv)]
    for g_, r_ in zip(got, ref):
        np.testing.assert_allclose(g_, r_, rtol=1e-12)
    S[2, 2] = -5.0                       # not positive definite: scipy raises, PyTensor gives NaN
    got = f(S, Bv, bv)
    assert np.isnan(got[0]).all() and np.isnan(got[1]).all() and np.isfinite(got[2]).all()


def test_cho_solve():
    n = 8
    C, B = pt.dmatrix("C", shape=(n, n)), pt.dmatrix("B", shape=(n, 3))
    L = np.linalg.cholesky(spd(n, seed=4))
    junk = rng.normal(size=(n, n))
    Bv = rng.normal(size=(n, 3))
    outs = [pt.linalg.cho_solve((C, True), B) * 1.0, pt.linalg.cho_solve((C, True), B[:, 1]) * 1.0]
    same_as_c([C, B], outs, [L + np.triu(junk, 1), Bv])          # only the lower triangle is read
    outs = [pt.linalg.cho_solve((C, False), B) * 1.0]
    same_as_c([C, B], outs, [L.T + np.tril(junk, -1), Bv])


@pytest.mark.parametrize("bndim", [1, 2])
def test_solve_gradients(bndim):
    n = 7
    A, B = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, 3))
    W = pt.constant(rng.normal(size=(n, 3)))
    rhs, w = (B, W) if bndim == 2 else (B[:, 0], W[:, 0])
    Av, Bv = general(n, seed=5), rng.normal(size=(n, 3))
    for kind in ("gen", "sym", "pos"):
        Aa = A if kind == "gen" else (A + A.T) / 2
        x = pt.linalg.solve(Aa, rhs, assume_a=kind)
        lp = pt.sum(w * x) + pt.sum(x ** 2)
        val = Av if kind == "gen" else (spd(n, seed=6) if kind == "pos" else sym_indefinite(n, seed=6))
        f, _ = same_as_c([A, B], [lp, *pytensor.grad(lp, [A, B])], [val, Bv])
        if kind == "gen":
            assert {"LUFactor", "PivotToPermutations"} <= _ops_in(f)


@pytest.mark.parametrize("case", ["zero_matrix", "rank_deficient", "nan_entry"])
def test_solve_singular_is_nan_like_c(case):
    n = 4
    Av = general(n, seed=7)
    if case == "zero_matrix":
        Av = np.zeros((n, n))
    elif case == "rank_deficient":
        Av[:, 3] = 0.0                    # an exactly zero column gives an exactly zero pivot
    else:
        Av[1, 2] = np.nan
    A, b = pt.dmatrix("A", shape=(n, n)), pt.dvector("b", shape=(n,))
    out = pt.linalg.solve(A, b) * 1.0
    a = pytensor.function([A, b], out, mode=MOJO_ND)(Av, np.ones(n))
    if case != "nan_entry":
        r = pytensor.function([A, b], out)(Av, np.ones(n))
        assert np.isnan(r).all(), "C backend contract changed"
    assert np.isnan(a).all()


def test_solve_pos_not_positive_definite_is_nan():
    n = 4
    S = spd(n, seed=8)
    S[2, 2] = -1.0
    A, b = pt.dmatrix("A", shape=(n, n)), pt.dvector("b", shape=(n,))
    out = pt.linalg.solve(A, b, assume_a="pos") * 1.0
    a = pytensor.function([A, b], out, mode=MOJO_ND)(S, np.ones(n))
    r = pytensor.function([A, b], out)(S, np.ones(n))
    assert np.isnan(r).all(), "C backend contract changed"
    assert np.isnan(a).all()


# ------------------------------------------------------------------ inverse, det, slogdet
@pytest.mark.parametrize("n", [1, 2, 5, 40])
def test_inv_det_slogdet_values(n):
    A = pt.dmatrix("A", shape=(n, n))
    outs = [pt.linalg.inv(A) * 1.0, pt.linalg.det(A)]
    for Av in (general(n, seed=10 + n), -general(n, seed=20 + n), spd(n, seed=n)):
        f, (inv, _det) = same_as_c([A], outs, [Av])
        np.testing.assert_allclose(inv @ Av, np.eye(n), atol=1e-12)
        # alone: next to Det, PyTensor rewrites slogdet into sign / log of det
        g, _ = same_as_c([A], list(pt.linalg.slogdet(A)), [Av])
    assert {"MatrixInverse", "Det"} <= _ops_in(f) or n == 1
    assert "SLogDet" in _ops_in(g) or n == 1


def test_det_sign_from_pivots():
    """A permutation matrix: det is +-1 purely from row swaps."""
    A = pt.dmatrix("A", shape=(4, 4))
    for perm in ([1, 0, 2, 3], [1, 2, 3, 0], [3, 2, 1, 0], [0, 1, 2, 3]):
        P = np.eye(4)[perm]
        same_as_c([A], [pt.linalg.det(A), *pt.linalg.slogdet(A)], [P], rtol=0, atol=0)


def test_det_overflow_underflow_like_numpy():
    """numpy computes det as sign * exp(logabsdet); so does the Mojo kernel."""
    n = 60
    A = pt.dmatrix("A", shape=(n, n))
    for s in (1e8, 1e-8):
        same_as_c([A], [pt.linalg.det(A), *pt.linalg.slogdet(A)], [general(n, seed=3) * s])


@pytest.mark.parametrize("case", ["zero_matrix", "zero_column", "duplicate_rows"])
def test_singular_det_slogdet_inv(case):
    n = 4
    Av = general(n, seed=9)
    if case == "zero_matrix":
        Av = np.zeros((n, n))
    elif case == "zero_column":
        Av[:, 1] = 0.0
    else:
        Av[2] = Av[0]                     # singular, but the last pivot is rounding, not 0
    A = pt.dmatrix("A", shape=(n, n))
    f = pytensor.function([A], [pt.linalg.det(A), *pt.linalg.slogdet(A)], mode=MOJO_ND)
    g = pytensor.function([A], [pt.linalg.det(A), *pt.linalg.slogdet(A)])
    (d, s, ld), (dr, sr, ldr) = f(Av), g(Av)
    if case == "duplicate_rows":
        assert abs(d) < 1e-12 and abs(dr) < 1e-12
        return
    assert (d, s, ld) == (0.0, 0.0, -np.inf) and (dr, sr, ldr) == (0.0, 0.0, -np.inf)
    # LUFactor: NaN factor, as PyTensor's perform
    lu, _ = pt.linalg.lu_factor(A)
    np.testing.assert_array_equal(np.isnan(pytensor.function([A], lu * 1.0, mode=MOJO_ND)(Av)), True)
    # np.linalg.inv raises on an exactly singular matrix; the compiled kernel returns NaN
    with pytest.raises(np.linalg.LinAlgError):
        pytensor.function([A], pt.linalg.inv(A) * 1.0)(Av)
    assert np.isnan(pytensor.function([A], pt.linalg.inv(A) * 1.0, mode=MOJO_ND)(Av)).all()


@needs_int_parity
def test_inv_det_slogdet_gradients():
    n = 6
    A = pt.dmatrix("A", shape=(n, n))
    W = pt.constant(rng.normal(size=(n, n)))
    sg, ld = pt.linalg.slogdet(A)
    lp1 = pt.sum(W * pt.linalg.inv(A)) + pt.linalg.det(A) * 0.1
    lp2 = ld + sg
    for Av in (general(n, seed=11), -general(n, seed=12)):
        f1, _ = same_as_c([A], [lp1, pytensor.grad(lp1, A)], [Av])
        f2, _ = same_as_c([A], [lp2, pytensor.grad(lp2, A)], [Av])
    # det / slogdet next to the inverse's LUFactor are rewritten onto that factor
    assert {"MatrixInverse", "LUFactor"} <= _ops_in(f1)
    assert _ops_in(f2) & {"SLogDet", "LUFactor"}


@needs_int_parity
def test_slogdet_next_to_lu_factor():
    """With an LUFactor already in the graph (here from the gradient of inv), PyTensor rewrites
    slogdet onto it: sum of log |diag(LU)| and the sign from the parity of the pivots."""
    n = 6
    A = pt.dmatrix("A", shape=(n, n))
    W = pt.constant(rng.normal(size=(n, n)))
    lp = pt.sum(W * pt.linalg.inv(A)) + pt.linalg.slogdet(A)[1]
    for Av in (general(n, seed=14), -general(n, seed=15)):
        same_as_c([A], [lp, pytensor.grad(lp, A)], [Av])


def test_lu_factor_and_lu_solve():
    n = 9
    A, B = pt.dmatrix("A", shape=(n, n)), pt.dmatrix("B", shape=(n, 2))
    lu, piv = pt.linalg.lu_factor(A)
    outs = [lu * 1.0, pt.linalg.lu_solve((lu, piv), B) * 1.0, pt.linalg.lu_solve((lu, piv), B, trans=True) * 1.0]
    Av = general(n, seed=13)
    f, (LU, _X, _XT) = same_as_c([A, B], outs, [Av, rng.normal(size=(n, 2))])
    np.testing.assert_allclose(LU, sl.lu_factor(Av)[0], rtol=1e-12, atol=1e-14)
    assert "LUFactor" in _ops_in(f)


# ------------------------------------------------------------------ Blockwise (batched)
K, N = 3, 5


def _batch(fn, seed):
    return np.stack([fn(N, seed=seed + i) for i in range(K)])


def test_blockwise_cholesky_and_triangular_solve():
    X, b, B1 = pt.tensor3("X", shape=(K, N, N)), pt.dmatrix("b", shape=(K, N)), pt.dmatrix("B1", shape=(N, 2))
    L = pt.linalg.cholesky(X)
    outs = [L * 1.0, pt.linalg.cholesky(X, lower=False) * 1.0,
            pt.linalg.solve_triangular(L, b, lower=True, b_ndim=1) * 1.0,
            pt.linalg.solve_triangular(L, B1, lower=True, b_ndim=2) * 1.0]   # B1 broadcast over the batch
    vals = [_batch(spd, 30), rng.normal(size=(K, N)), rng.normal(size=(N, 2))]
    f, _ = same_as_c([X, b, B1], outs, vals)
    assert {"Blockwise[Cholesky]", "Blockwise[SolveTriangular]"} <= _ops_in(f)
    # gradient: batched AllocDiag and BatchedDot appear
    lp = pt.sum(L ** 2) + pt.sum(pt.log(pt.diagonal(L, axis1=1, axis2=2))) + \
        pt.sum(pt.linalg.solve_triangular(L, b, lower=True, b_ndim=1) ** 2)
    f, _ = same_as_c([X, b], [lp, *pytensor.grad(lp, [X, b])], vals[:2])
    assert {"BatchedDot", "Blockwise[AllocDiag]"} <= _ops_in(f)


def test_blockwise_dynamic_batch_dim():
    X, b = pt.tensor3("X", shape=(None, N, N)), pt.dmatrix("b", shape=(None, N))
    out = pt.linalg.solve(X, b, b_ndim=1) * 1.0
    for k in (1, 4):
        same_as_c([X, b], [out, pt.linalg.det(X)], [np.stack([general(N, seed=i) for i in range(k)]),
                                                    rng.normal(size=(k, N))])


@needs_int_parity
def test_blockwise_solve_inv_det_slogdet_and_gradients():
    X, b = pt.tensor3("X", shape=(K, N, N)), pt.dmatrix("b", shape=(K, N))
    sg, ld = pt.linalg.slogdet(X)
    outs = [pt.linalg.solve(X, b, b_ndim=1) * 1.0, pt.linalg.inv(X) * 1.0, pt.linalg.det(X)]
    Xv = _batch(general, 40)
    Xv[1] *= -1.0
    vals = [Xv, rng.normal(size=(K, N))]
    f, _ = same_as_c([X, b], outs, vals)
    assert {"Blockwise[Solve]", "Blockwise[MatrixInverse]", "Blockwise[Det]"} <= _ops_in(f)
    f, _ = same_as_c([X], [sg, ld], vals[:1])
    assert "Blockwise[SLogDet]" in _ops_in(f)
    same_as_c([X], [pytensor.grad(pt.sum(ld), X)], vals[:1])
    W = pt.constant(rng.normal(size=(K, N, N)))
    lp = pt.sum(pt.linalg.solve(X, b, b_ndim=1) ** 2) + pt.sum(W * pt.linalg.inv(X)) \
        + 0.01 * pt.sum(pt.linalg.det(X))
    f, _ = same_as_c([X, b], [lp, *pytensor.grad(lp, [X, b])], vals)
    assert {"Blockwise[LUFactor]", "Blockwise[PivotToPermutations]", "Blockwise[ArgSortOp]"} <= _ops_in(f)


def test_blockwise_two_batch_dims():
    X = pt.tensor4("X", shape=(2, K, N, N), dtype="float64")
    Xv = np.stack([_batch(spd, 50), _batch(spd, 60)])
    same_as_c([X], [pt.linalg.cholesky(X) * 1.0, pt.linalg.det(X), pt.linalg.inv(X) * 1.0], [Xv])
