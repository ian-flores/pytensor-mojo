"""Phase 11: Scan in generated Mojo code vs the C backend (rtol 1e-12), values and gradients."""
import pathlib, sys
import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

rng = np.random.default_rng(11)
f64 = np.float64


def same_as_c(ins, outs, vals):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)
    return f


def test_cumulative_recurrence_value_and_grad():
    x = pt.dvector("x", shape=(37,))
    cs, _ = pytensor.scan(lambda xi, acc: acc + xi, sequences=[x], outputs_info=[pt.constant(f64(0))])
    cost = (cs ** 2).sum()
    same_as_c([x], [cs, cost, pytensor.grad(cost, x)], [rng.normal(size=37)])


def test_ar2_mitsot_value_and_grad():
    """y_t = a y_{t-1} + b y_{t-2} + e_t: a mit-sot with taps (-2, -1)."""
    e = pt.dvector("e", shape=(50,))
    a, b = pt.dscalar("a"), pt.dscalar("b")
    y0 = pt.dvector("y0", shape=(2,))
    ys, _ = pytensor.scan(lambda et, y2, y1, a, b: a * y1 + b * y2 + et,
                          sequences=[e], outputs_info=[dict(initial=y0, taps=[-2, -1])], non_sequences=[a, b])
    cost = (ys ** 2).sum() + ys[-1]
    same_as_c([e, a, b, y0], [ys, cost, *pytensor.grad(cost, [e, a, b, y0])],
              [rng.normal(size=50), 0.5, -0.2, rng.normal(size=2)])


def test_non_sequence_parameter_value_and_grad():
    """GARCH-like: h_t = w + alpha r_{t-1}^2 + beta h_{t-1}, gradient w.r.t. the non-sequences."""
    r = pt.dvector("r", shape=(80,))
    w, al, be = pt.dscalar("w"), pt.dscalar("al"), pt.dscalar("be")
    hs, _ = pytensor.scan(lambda rt, h, w, al, be: w + al * rt ** 2 + be * h,
                          sequences=[r], outputs_info=[pt.constant(f64(1.0))], non_sequences=[w, al, be])
    ll = -0.5 * (pt.log(hs) + r ** 2 / hs).sum()
    same_as_c([r, w, al, be], [hs, ll, *pytensor.grad(ll, [w, al, be])], [rng.normal(size=80), 0.1, 0.2, 0.6])


def test_vector_state_with_matrix_value_and_grad():
    """HMM-like forward recursion on a vector state through a 2x2 matrix (logsumexp)."""
    lp = pt.dmatrix("lp", shape=(40, 2))
    T = pt.dmatrix("T", shape=(2, 2))
    a0 = pt.dvector("a0", shape=(2,))

    def step(lpt, acc, T):
        m = acc[:, None] + pt.log(T)
        mx = m.max(axis=0)
        return mx + pt.log(pt.exp(m - mx).sum(axis=0)) + lpt

    accs, _ = pytensor.scan(step, sequences=[lp], outputs_info=[a0], non_sequences=[T])
    cost = pt.logsumexp(accs[-1])
    Tv = np.array([[0.8, 0.2], [0.3, 0.7]])
    same_as_c([lp, T, a0], [accs, cost, *pytensor.grad(cost, [lp, T, a0])],
              [rng.normal(size=(40, 2)), Tv, rng.normal(size=2)])


def test_ring_buffer_last_value_only():
    """When only the last state is used PyTensor stores 1-2 slots: the ring path and rotation."""
    x = pt.dvector("x", shape=(25,))
    cs, _ = pytensor.scan(lambda xi, acc: 0.9 * acc + xi, sequences=[x], outputs_info=[pt.constant(f64(0))])
    out = cs[-1]
    same_as_c([x], [out, pytensor.grad(out, x)], [rng.normal(size=25)])


def test_missing_ops_reports_unsupported_scan_variants():
    from pytensor.compile.mode import Mode
    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import QUERY, _Capture
    n = pt.lscalar("n")
    cs, _ = pytensor.scan(lambda acc: acc * 2.0, outputs_info=[pt.constant(f64(1))], n_steps=n)
    _Capture.sink.clear()
    pytensor.function([n], cs[-1], mode=Mode(_Capture(), QUERY))
    t, _ = missing_ops(_Capture.sink[-1])
    assert "Scan[dynamic n_steps]" in t
    with pytest.raises(NotImplementedError, match="dynamic n_steps"):
        pytensor.function([n], cs[-1], mode=MOJO_ND)


def test_split_and_any():
    x = pt.dvector("x", shape=(10,))
    a, b, c = pt.split(x, [3, 4, 3], n_splits=3, axis=0)
    same_as_c([x], [a * 2, b.sum(), c[::-1] + 1.0], [rng.normal(size=10)])
    m = pt.dmatrix("m", shape=(3, 4))
    f = pytensor.function([m], pt.switch(pt.any(pt.isnan(m)), f64(1), f64(0)), mode=MOJO_ND)
    z = np.zeros((3, 4))
    assert f(z) == 0
    z[1, 2] = np.nan
    assert f(z) == 1


def test_join_nd_any_axis():
    a = pt.dmatrix("a", shape=(3, 2))
    b = pt.dmatrix("b", shape=(3, 1))
    c = pt.dtensor3("c", shape=(2, 3, 2))
    same_as_c([a, b, c], [pt.join(1, a, b) * 2.0, pt.join(0, a, a + 1.0) + 0.0, pt.join(2, c, c * 3.0) - 1.0,
                          pt.join(-1, a, b).sum(axis=0)],
              [rng.normal(size=(3, 2)), rng.normal(size=(3, 1)), rng.normal(size=(2, 3, 2))])
