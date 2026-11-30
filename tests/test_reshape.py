"""Phase 12: Reshape in generated Mojo code vs the C backend (rtol 1e-12), values and gradients."""
import pathlib, sys
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(12)


def same_as_c(ins, outs, vals):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)
    return f


def test_contiguous_view_value_and_grad():
    z = pt.dvector("z", shape=(12,))
    w = pt.dvector("w", shape=(4,))
    M = z.reshape((3, 4))
    cost = ((M * w).sum(axis=1) ** 2).sum() + pt.exp(M[1]).sum()
    same_as_c([z, w], [M * 2.0, cost, *pytensor.grad(cost, [z, w])], [rng.normal(size=12), rng.normal(size=4)])


def test_flatten_and_minus_one():
    A = pt.dmatrix("A", shape=(3, 5))
    v = A.reshape((-1,))
    T = A.reshape((5, -1, 1))
    cost = (pt.sin(v) * pt.arange(15.0)).sum() + (T ** 2).sum()
    same_as_c([A], [v + 1.0, T - 1.0, cost, pytensor.grad(cost, A)], [rng.normal(size=(3, 5))])


def test_non_contiguous_input_is_copied():
    """Transpose and stepped slice: the reshape must copy, not reinterpret memory."""
    A = pt.dmatrix("A", shape=(4, 6))
    t = A.T.reshape((24,))
    s = A[:, ::2].reshape((3, 4))
    cost = (t * pt.arange(24.0)).sum() + (s ** 3).sum()
    same_as_c([A], [t * 1.0, s + 0.0, cost, pytensor.grad(cost, A)], [rng.normal(size=(4, 6))])


def test_tensor3_roundtrip_and_broadcast():
    x = pt.dtensor3("x", shape=(2, 3, 4))
    a = pt.dscalar("a")
    m = x.reshape((6, 4))
    b = pt.alloc(a, 3, 4).reshape((12,))         # broadcast (stride-0) input
    cost = (m @ pt.ones(4)).sum() + (b * pt.arange(12.0)).sum() + (m.reshape((2, 3, 4)) * x).sum()
    same_as_c([x, a], [m * 1.5, b + 0.0, cost, *pytensor.grad(cost, [x, a])], [rng.normal(size=(2, 3, 4)), 0.7])


def test_reshape_lifted_through_elementwise():
    """reshape(f(x)) with f elementwise is rewritten to f(reshape(x)) so the loop stays fused."""
    from pytensor.compile.mode import Mode
    from pytensor.tensor.elemwise import Elemwise
    from pytensor.tensor.shape import Reshape
    from pytensor_mojo import fusion_rewrites
    from pytensor_mojo.ndlinker import QUERY, _Capture
    X = pt.dmatrix("X", shape=(5, 8))
    y = pt.dvector("y", shape=(40,))
    out = ((pt.exp(X) * 2.0 + 1.0).reshape((40,)) * y).sum()
    _Capture.sink.clear()
    pytensor.function([X, y], out, mode=Mode(_Capture(), QUERY))
    fg = fusion_rewrites.prepare(_Capture.sink[-1])
    for n in fg.apply_nodes:
        if isinstance(n.op, Reshape):
            assert n.inputs[0].owner is None or not isinstance(n.inputs[0].owner.op, Elemwise), n
    same_as_c([X, y], [out, *pytensor.grad(out, [X, y])], [rng.normal(size=(5, 8)), rng.normal(size=40)])


def test_symbolic_shape_reported_by_missing_ops():
    from pytensor.compile.mode import Mode
    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import QUERY, _Capture
    x = pt.dvector("x")
    n = pt.lscalar("n")
    out = x.reshape((n, -1)).sum(axis=0)
    _Capture.sink.clear()
    pytensor.function([x, n], out, mode=Mode(_Capture(), QUERY))
    t, _ = missing_ops(_Capture.sink[-1])
    assert "Reshape[symbolic shape]" in t
    with pytest.raises(NotImplementedError):
        pytensor.function([x, n], out, mode=MOJO_ND)


def test_prod_value_and_grad():
    """CAReduce[Mul] (prod) and the MulWithoutZeros product in its gradient (2-D HSGP needs prod)."""
    A = pt.dmatrix("A", shape=(3, 4))
    v = pt.dvector("v", shape=(5,))
    cost = A.prod(axis=1).sum() + pt.log(pt.abs(v.prod())) + (A ** 2).prod(axis=0).sum()
    same_as_c([A, v], [A.prod(), A.prod(axis=0), cost, *pytensor.grad(cost, [A, v])],
              [rng.uniform(0.5, 1.5, size=(3, 4)), rng.normal(size=5)])
    Z = rng.uniform(0.5, 1.5, size=(3, 4))
    Z[1, 2] = 0.0                                # zero entry: exercises the zero-aware gradient
    same_as_c([A], [A.prod(axis=1), pytensor.grad(A.prod(axis=1).sum(), A)], [Z])


def _missing(ins, out):
    from pytensor.compile.mode import Mode
    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import QUERY, _Capture
    _Capture.sink.clear()
    pytensor.function(ins, out, mode=Mode(_Capture(), QUERY))
    return missing_ops(_Capture.sink[-1])[0]


@pytest.mark.parametrize("case", ["all_some_axes", "outer_index", "vector_and_scalar_index"])
def test_missing_ops_names_gallery_blockers(case):
    """Patterns from gallery notebooks that codegen cannot emit must be reported, not hidden:
    occupancy (All over axes 1, 2), MOGP (W[i[:, None], i[None, :]]), CFA_SEM (x[idx, k])."""
    if case == "all_some_axes":
        x = pt.dtensor3("x", shape=(2, 5, 3))
        out = pt.switch(pt.all(x > 0, axis=(1, 2)), 1.0, 0.0).sum()
        assert "CAReduce[AND] over some axes" in _missing([x], out)
    elif case == "outer_index":
        W = pt.dmatrix("W", shape=(5, 5))
        i = np.array([0, 2, 4, 1], dtype="int32")
        out = W[i[:, None], i[None, :]].sum()
        assert "AdvancedSubtensor[N-d source or several index arrays]" in _missing([W], out)
    else:
        x = pt.dmatrix("x", shape=(6, 2))
        k = pt.lscalar("k")
        out = x[np.array([0, 3, 5, 5]), k].sum()
        assert "AdvancedSubtensor[N-d source or several index arrays]" in _missing([x, k], out)
