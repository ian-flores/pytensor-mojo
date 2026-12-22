"""Phase 14: fused gathers / scatters and row reductions vs the C backend (rtol 1e-12)."""
import pathlib
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(14)


def same_as_c(ins, outs, vals):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_matrix_factorization_value_and_grad():
    """PMF pattern: (U[i] * V[j]).sum(-1) with repeated rows; lazy row gathers, the fused row
    sum, and the gradient's row scatter-adds fed straight from the Elemwise loop."""
    U = pt.dmatrix("U", shape=(7, 10))
    V = pt.dmatrix("V", shape=(5, 10))
    i = rng.integers(0, 7, size=60)
    j = rng.integers(0, 5, size=60)
    r = rng.normal(size=60)
    pred = (U[i] * V[j]).sum(axis=-1)
    ll = -0.5 * ((r - pred) ** 2).sum() - 0.5 * (U ** 2).sum() - 0.5 * (V ** 2).sum()
    same_as_c([U, V], [pred, ll, *pytensor.grad(ll, [U, V])], [rng.normal(size=(7, 10)), rng.normal(size=(5, 10))])


def test_row_gather_with_other_consumers_is_materialized():
    """The same gathered rows feed an Elemwise (read in place) and a Dot and a Sum (copied)."""
    X = pt.dmatrix("X", shape=(6, 3))
    w = pt.dvector("w", shape=(3,))
    G = X[np.array([5, 0, 0, 2, 4])]
    out = [G * 2.0, G @ w, G.sum(axis=0), pt.exp(G).sum()]
    same_as_c([X, w], [*out, pytensor.grad(out[3] + out[1].sum(), X)], [rng.normal(size=(6, 3)), rng.normal(size=3)])


def test_row_sum_fusion_and_non_fused_cases():
    A = pt.dmatrix("A", shape=(9, 11))
    B = pt.dmatrix("B", shape=(9, 11))
    T = pt.dtensor3("T", shape=(2, 3, 13))
    p = A * B
    fused = (pt.exp(A) * B).sum(axis=-1)          # only use is the row sum: fused
    shared = p.sum(axis=1) + p[:, 0]              # also used elsewhere: not fused
    t3 = (T * 2.0 + 1.0).sum(axis=-1)
    same_as_c([A, B, T], [fused, shared, t3], [rng.normal(size=(9, 11)), rng.normal(size=(9, 11)), rng.normal(size=(2, 3, 13))])


def test_scatter_fusion_when_base_is_computed_later():
    """inc_subtensor(base[idx], f(...)) where the base comes after the value in toposort."""
    U = pt.dmatrix("U", shape=(4, 8))
    G = pt.dmatrix("G", shape=(10, 8))
    idx = np.array([3, 1, 1, 0, 3, 3, 2, 1, 0, 0])
    out = pt.inc_subtensor((pt.sin(U) * 3.0)[idx], pt.exp(G) * 0.5)
    setv = pt.set_subtensor(U[idx[:4]], G[:4] * 2.0)    # set: never fused
    same_as_c([U, G], [out, setv], [rng.normal(size=(4, 8)), rng.normal(size=(10, 8))])


def test_const_multi_index_is_flattened_to_1d():
    from pytensor.compile.mode import Mode
    from pytensor.tensor.subtensor import AdvancedIncSubtensor, AdvancedSubtensor

    from pytensor_mojo import fusion_rewrites
    from pytensor_mojo.ndlinker import QUERY, _Capture
    x = pt.dmatrix("x", shape=(7, 4))
    idx = np.array([0, 3, 6, 6, 1])
    cost = (pt.exp(x[idx, 2]) + x[idx, -1] ** 2).sum()
    _Capture.sink.clear()
    pytensor.function([x], [cost, pytensor.grad(cost, x)], mode=Mode(_Capture(), QUERY))
    fg = fusion_rewrites.prepare(_Capture.sink[-1])
    for n in fg.apply_nodes:
        if isinstance(n.op, (AdvancedSubtensor, AdvancedIncSubtensor)):
            assert n.inputs[0].type.ndim == 1, n
    same_as_c([x], [cost, pytensor.grad(cost, x)], [rng.normal(size=(7, 4))])


def test_row_gather_as_graph_and_scan_step_output():
    import numpy as np
    X = pt.dmatrix("X", shape=(5, 3))
    idx = np.array([4, 0, 2])
    ys, _ = pytensor.scan(lambda t, X: X[idx] * t, sequences=[pt.arange(1.0, 4.0)], non_sequences=[X])
    zs, _ = pytensor.scan(lambda t, X: X[idx], sequences=[pt.arange(3)], non_sequences=[X])
    same_as_c([X], [X[idx], ys, zs], [rng.normal(size=(5, 3))])
