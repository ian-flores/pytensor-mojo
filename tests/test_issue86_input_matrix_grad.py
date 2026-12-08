"""Issue #86: gradients of products with a matrix that is a function INPUT (not a constant).

The gradient of exp(X @ b).sum() w.r.t. b contains X.T @ r; with X an input the transpose is
a graph node feeding the fused column-dot path. Compared against PyTensor's default mode.
"""
import pathlib, sys
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(86)


def _check(ins, outs, vals, rtol=1e-10):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-12)
    return f


def test_grad_matvec_input_matrix():
    # the reproduction from the issue: fully static shapes
    X = pt.tensor("X", shape=(100, 5), dtype="float64")
    b = pt.tensor("b", shape=(5,), dtype="float64")
    g = pytensor.grad(pt.exp(X @ b).sum(), b)
    _check([X, b], [g], [rng.normal(size=(100, 5)) * 0.3, rng.normal(size=5) * 0.3])


def test_grad_matvec_input_matrix_runtime_rows():
    # number of rows unknown statically: runtime N differs from any static shape, X non-square
    X = pt.tensor("X", shape=(None, 4), dtype="float64")
    b = pt.dvector("b", shape=(4,))
    g = pytensor.grad(pt.exp(X @ b).sum(), b)
    f = pytensor.function([X, b], g, mode=MOJO_ND)
    ref = pytensor.function([X, b], g)
    for n in (13, 2, 1, 257):
        Xv, bv = rng.normal(size=(n, 4)) * 0.3, rng.normal(size=4) * 0.3
        np.testing.assert_allclose(f(Xv, bv), ref(Xv, bv), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(f(Xv, bv), Xv.T @ np.exp(Xv @ bv), rtol=1e-10, atol=1e-12)


def test_grad_matvec_fully_dynamic_shapes():
    X, b = pt.dmatrix("X"), pt.dvector("b")
    g = pytensor.grad(pt.exp(X @ b).sum(), b)
    _check([X, b], [g], [rng.normal(size=(7, 3)) * 0.3, rng.normal(size=3) * 0.3])


def test_transpose_used_twice():
    X = pt.dmatrix("X", shape=(9, 4))
    r, s = pt.dvector("r", shape=(9,)), pt.dvector("s", shape=(9,))
    XT = X.T
    outs = [pt.exp(XT @ pt.exp(r)) + XT @ s, (XT @ (r * s)).sum()]
    _check([X, r, s], outs, [rng.normal(size=(9, 4)), rng.normal(size=9), rng.normal(size=9)])


def test_grad_wrt_matrix_and_vector():
    X = pt.dmatrix("X", shape=(20, 3))
    b = pt.dvector("b", shape=(3,))
    cost = pt.exp(X @ b).sum()
    gX, gb = pytensor.grad(cost, [X, b])
    _check([X, b], [gX, gb], [rng.normal(size=(20, 3)) * 0.3, rng.normal(size=3) * 0.3])


def test_grad_matmat_input_matrix():
    X = pt.dmatrix("X", shape=(11, 4))
    B = pt.dmatrix("B", shape=(4, 2))
    cost = pt.exp(X @ B).sum()
    gX, gB = pytensor.grad(cost, [X, B])
    _check([X, B], [gX, gB], [rng.normal(size=(11, 4)) * 0.3, rng.normal(size=(4, 2)) * 0.3])
