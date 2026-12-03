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


def same_as_c_many(ins, outs, valsets):
    """Like same_as_c, over several input sets (run-time lengths change the output shapes)."""
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for vals in valsets:
        for a, b in zip(f(*vals), g(*vals)):
            assert np.shape(a) == np.shape(b)
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)


def test_runtime_sequence_length_value_and_grad():
    """n_steps = x.shape[0] read from the shape table (sit-sot, nit-sot), gradients included."""
    x = pt.dvector("x")
    w = pt.dscalar("w")
    cs = pytensor.scan(lambda xi, acc, w: w * acc + xi, sequences=[x], outputs_info=[pt.constant(f64(0))],
                       non_sequences=[w], return_updates=False)
    sq = pytensor.scan(lambda xi: xi ** 2, sequences=[x], return_updates=False)   # nit-sot
    cost = (cs ** 2).sum() + sq[::2].sum()
    same_as_c_many([x, w], [cs, sq, cost, *pytensor.grad(cost, [x, w])],
                   [[rng.normal(size=k), 0.7] for k in (1, 2, 9, 40)])


def test_runtime_index_and_slice_bounds():
    """Indices and slice bounds that are Int expressions of shapes and int64 inputs."""
    x = pt.dvector("x")
    k = pt.lscalar("k")
    outs = [x[x.shape[0] - 1] * 2.0, x[-x.shape[0]] + 1.0, x[:k] * 3.0, x[k:] + 0.0, x[::-1] * 1.0,
            x[1::3] + 0.0, pt.set_subtensor(x[:k], 0.0), pt.inc_subtensor(x[k - 1:], 1.0)]
    same_as_c_many([x, k], outs, [[rng.normal(size=m), j] for m, j in ((5, 2), (8, 1), (7, -3), (4, 9))])


def test_runtime_length_ar2_mitsot_value_and_grad():
    e = pt.dvector("e")
    a, b = pt.dscalar("a"), pt.dscalar("b")
    y0 = pt.dvector("y0", shape=(2,))
    ys = pytensor.scan(lambda et, y2, y1, a, b: a * y1 + b * y2 + et, sequences=[e],
                       outputs_info=[dict(initial=y0, taps=[-2, -1])], non_sequences=[a, b], return_updates=False)
    cost = (ys ** 2).sum() + ys[-1]
    same_as_c_many([e, a, b, y0], [ys, cost, *pytensor.grad(cost, [e, a, b, y0])],
                   [[rng.normal(size=k), 0.5, -0.2, rng.normal(size=2)] for k in (1, 3, 33)])


def test_integer_input_n_steps_value_and_grad():
    """n_steps from an int64 input: the loop bound and buffer sizes are read at run time."""
    n = pt.lscalar("n")
    a, x0 = pt.dscalar("a"), pt.dscalar("x0")
    xs = pytensor.scan(lambda acc, a: a * acc + 1.0, outputs_info=[x0], non_sequences=[a], n_steps=n,
                       return_updates=False)
    last = xs[-1]                         # only the last state: a 1-2 slot ring buffer
    full = (xs ** 2).sum()                # the whole trace: n rows
    same_as_c_many([n, a, x0], [last, *pytensor.grad(last, [a, x0])], [[k, 0.9, 0.3] for k in (1, 2, 7, 50)])
    same_as_c_many([n, a, x0], [xs, full, *pytensor.grad(full, [a, x0])], [[k, 0.9, 0.3] for k in (1, 4, 25)])


def test_missing_ops_reports_unsupported_scan_variants():
    from pytensor.compile.mode import Mode
    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor.scan.utils import until
    from pytensor_mojo.ndlinker import QUERY, _Capture

    def gaps(ins, outs):
        _Capture.sink.clear()
        pytensor.function(ins, outs, mode=Mode(_Capture(), QUERY))
        return missing_ops(_Capture.sink[-1])[0]

    # n_steps computed from a float value: not an expression of shapes / integer inputs
    s = pt.dscalar("s")
    n = pt.cast(pt.floor(s), "int64")
    cs = pytensor.scan(lambda acc: acc * 2.0, outputs_info=[pt.constant(f64(1))], n_steps=n, return_updates=False)
    assert "Scan[n_steps from a computed value]" in gaps([s], cs[-1])
    with pytest.raises(NotImplementedError, match="unsupported"):
        pytensor.function([s], cs[-1], mode=MOJO_ND)
    # while-loops stop on a data-dependent step: their output length is not known before the call
    x0 = pt.dscalar("x0")
    ws = pytensor.scan(lambda acc: (acc * 2.0, until(acc > 100.0)),
                       outputs_info=[x0], n_steps=50, return_updates=False)
    assert "Scan[while]" in gaps([x0], ws[-1])
    # supported run-time lengths report nothing
    k = pt.lscalar("k")
    ok = pytensor.scan(lambda acc: acc * 2.0, outputs_info=[pt.constant(f64(1))], n_steps=k, return_updates=False)
    assert gaps([k], ok) == []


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


def test_elemwise_on_length_one_view_typed_unknown():
    """Neg(q[:1]) is typed (?,) and its only input has length 1: the loop length is 1 (the latent
    pm.AR failure 'cannot infer loop length' was this, not a Scan)."""
    q = pt.dvector("q", shape=(11,))
    same_as_c([q], [-q[:1], pt.exp(q[:1]) * 2.0, -q[10:]], [rng.normal(size=11)])


@pytest.mark.parametrize("order", [1, 2])
def test_latent_ar_model_logp_dlogp_match_pymc(order):
    """pm.AR as a free (latent) variable, with a likelihood on top, through the sampler C ABI."""
    import pymc as pm
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    with pm.Model() as m:
        rho = pm.Normal("rho", 0, 0.3, shape=order)
        s = pm.HalfNormal("s", 1.0)
        x = pm.AR("x", rho=rho, sigma=s, init_dist=pm.Normal.dist(0, 1, shape=order), steps=20)
        pm.Normal("y", x, 0.5, observed=np.random.default_rng(0).normal(size=20 + order))
    name = f"arlat{order}"
    so, data, dim, _ = compile_model_capi(m, name)
    f = CapiModel(so, name, data)
    lpf, dlf = m.compile_logp(), m.compile_dlogp()
    ip = m.initial_point()
    r = np.random.default_rng(order)
    for scale in (0.1, 1.0, 2.5):
        q = r.normal(scale=scale, size=dim)
        point, i = {}, 0
        for v in m.value_vars:
            n = ip[v.name].size
            point[v.name] = q[i:i + n].reshape(ip[v.name].shape)
            i += n
        rc, lp, g = f(q)
        assert rc == 0
        np.testing.assert_allclose(lp, lpf(point), rtol=1e-10)
        np.testing.assert_allclose(g, dlf(point), rtol=1e-10, atol=1e-12)


def test_latent_ar_issue_example_compiles():
    """The exact call from the 2026-12-03 distribution sweep (#26)."""
    import pymc as pm
    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    with pm.Model() as m:
        pm.AR("x", rho=[0.5], sigma=1.5, init_dist=pm.Normal.dist(0, 1), steps=10)
    so, data, dim, _ = compile_model_capi(m, "arsweep")
    f = CapiModel(so, "arsweep", data)
    q = rng.normal(size=dim)
    rc, lp, g = f(q)
    assert rc == 0 and dim == 11
    np.testing.assert_allclose(lp, m.compile_logp()({"x": q}), rtol=1e-10)
    np.testing.assert_allclose(g, m.compile_dlogp()({"x": q}), rtol=1e-10, atol=1e-12)
