"""Phase 13: advanced indexing with several index arrays, and all() over some axes.

Values and gradients against the C backend at rtol 1e-12. The gradient of a gather is an
inc_subtensor with the same index arrays, so every gradient here also exercises the scatter.
"""
import pathlib
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(13)


def same_as_c(ins, outs, vals):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)


def test_outer_index_pair_mogp_pattern():
    """W[i[:, None], i[None, :]] (MOGP-Coregion-Hadamard): 2-D broadcast of two index arrays."""
    W = pt.dmatrix("W", shape=(5, 5))
    i = np.array([0, 2, 4, 1, 2, 3], dtype="int32")
    K = W[i[:, None], i[None, :]]
    cost = (K * np.arange(36.0).reshape(6, 6)).sum() + (K ** 2).sum()
    same_as_c([W], [K, cost, pytensor.grad(cost, W)], [rng.normal(size=(5, 5))])


def test_vector_and_constant_scalar_index_cfa_pattern():
    """x[idx, k] with a constant k (CFA_SEM, GLM-discrete-choice): 1-D and 0-d arrays."""
    x = pt.dmatrix("x", shape=(7, 3))
    idx = np.array([0, 3, 6, 6, 1, 0, 2, 5])
    v = x[idx, 1] * 2.0 + x[idx, 2]
    cost = (pt.exp(v) * np.linspace(0, 1, 8)).sum()
    same_as_c([x], [v, cost, pytensor.grad(cost, x)], [rng.normal(size=(7, 3))])


def test_symbolic_scalar_and_negative_indices():
    x = pt.dmatrix("x", shape=(6, 4))
    k = pt.lscalar("k")
    idx = np.array([-1, 0, -6, 3])
    v = x[idx, k]
    cost = (v ** 3).sum()
    same_as_c([x, k], [v, cost, pytensor.grad(cost, x)], [rng.normal(size=(6, 4)), -2])


def test_row_col_pairs_and_duplicates():
    """GLM-discrete-choice: (n, 4)[(n, 1), (n, 1)]; CFA_SEM: (2, 2)[(3,), (3,)] with repeats."""
    P = pt.dmatrix("P", shape=(9, 4))
    r = np.arange(9)[:, None]
    c = np.array([0, 3, 1, 1, 2, 0, 3, 2, 1])[:, None]
    picked = P[r, c]                          # (9, 1)
    L = pt.dmatrix("L", shape=(2, 2))
    d = L[np.array([0, 1, 1]), np.array([1, 0, 1])]
    cost = pt.log(pt.exp(picked).sum()) + (d * np.array([1.0, 2.0, 3.0])).sum() + (L[[1, 1], [0, 0]] ** 2).sum()
    same_as_c([P, L], [picked, d, cost, *pytensor.grad(cost, [P, L])], [rng.normal(size=(9, 4)), rng.normal(size=(2, 2))])


def test_slice_then_index_arrays_and_separated_arrays():
    X = pt.dtensor3("X", shape=(2, 4, 5))
    i = np.array([0, 3, 1])
    j = np.array([4, 0, 2])
    a = X[:, i, j]                            # consecutive after a slice: (2, 3)
    b = X[np.array([1, 0, 1]), :, j]          # separated by a slice: broadcast dims first, (3, 4)
    cost = (a * 1.5).sum() + (b ** 2).sum()
    same_as_c([X], [a, b, cost, pytensor.grad(cost, X)], [rng.normal(size=(2, 4, 5))])


def test_set_subtensor_with_two_index_arrays():
    W = pt.dmatrix("W", shape=(4, 4))
    v = pt.dvector("v", shape=(3,))
    out = pt.set_subtensor(W[np.array([0, 2, 3]), np.array([1, 1, 0])], v) * 2.0
    same_as_c([W, v], [out, *pytensor.grad((out ** 2).sum(), [W, v])], [rng.normal(size=(4, 4)), rng.normal(size=3)])


@pytest.mark.parametrize("axis", [(1, 2), (0,), (2,), (0, 2)])
def test_all_over_some_axes(axis):
    """occupancy: all(x > 0, axis=(1, 2)) on a 3-D array."""
    x = pt.dtensor3("x", shape=(3, 4, 2))
    keep = pt.all(x > -0.5, axis=axis)
    out = pt.switch(keep, np.float64(1.0), np.float64(0.0)) * 2.0
    v = rng.normal(size=(3, 4, 2))
    v[0] = 1.0                                # one slab all true, so both outcomes occur
    same_as_c([x], [out, out.sum()], [v])


def test_missing_ops_now_empty_for_gallery_patterns():
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import QUERY, _Capture
    W = pt.dmatrix("W", shape=(5, 5))
    i = np.array([0, 2, 4], dtype="int32")
    x = pt.dtensor3("x", shape=(2, 5, 3))
    out = W[i[:, None], i[None, :]].sum() + pt.switch(pt.all(x > 0, axis=(1, 2)), 1.0, 0.0).sum()
    _Capture.sink.clear()
    pytensor.function([W, x], [out, *pytensor.grad(out, [W])], mode=Mode(_Capture(), QUERY))
    assert missing_ops(_Capture.sink[-1]) == ([], [])


def test_missing_ops_still_reports_unsupported_indexing():
    """Bool masks computed from model variables are not emitted. Index arrays of rank > 1 with
    runtime shapes are, since #28."""
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import QUERY, _Capture
    W = pt.dmatrix("W", shape=(5, 5))
    I = pt.lmatrix("I")                        # runtime shape
    _Capture.sink.clear()
    pytensor.function([W, I], W[I, I].sum(), mode=Mode(_Capture(), QUERY))
    assert missing_ops(_Capture.sink[-1]) == ([], [])
    same_as_c([W, I], [W[I, I].sum(), W[I, I] * 2.0], [rng.normal(size=(5, 5)), np.array([[0, 4], [2, 2], [1, 3]])])
    x = pt.dvector("x", shape=(6,))
    _Capture.sink.clear()
    pytensor.function([x], x[x > 0].sum(), mode=Mode(_Capture(), QUERY))
    assert missing_ops(_Capture.sink[-1])[0], "bool-mask indexing must be reported"


def test_bool_mask_index_raises_instead_of_wrong_result():
    """Regression: x[x > 0] used to go to the 1-D gather, which read the mask as indices."""
    x = pt.dvector("x", shape=(6,))
    with pytest.raises(NotImplementedError, match="bool|index"):
        pytensor.function([x], x[x > 0].sum(), mode=MOJO_ND)
