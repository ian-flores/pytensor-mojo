"""SortOp / ArgSortOp (issue #25) vs PyTensor's Python backend (NumPy's np.sort / np.argsort),
their gradient, and a small PyMC model with order statistics vs PyMC's logp / dlogp.

PyTensor's default ``kind`` is ``"quicksort"``. Sorted values do not depend on the kind. The
generated argsort is stable (ties keep input order, NaN last), which is NumPy's
``kind="stable"`` order and also what ``"quicksort"`` gives on rows without ties, so tie tests
compare against ``kind="stable"``. The reference is the ``py`` linker: the default mode here
is numba, whose argsort ignores ``kind="stable"``.
"""
import pathlib
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.compile.mode import Mode

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench" / "posteriordb")]
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND  # noqa: E402

PY = Mode(linker="py", optimizer="fast_run")
rng = np.random.default_rng(25)


def ar(n):
    return pt.arange(n, dtype="float64")


def same_as_py(ins, outs, vals, rtol=0.0):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs, mode=PY)
    for a, b in zip(f(*vals), g(*vals)):
        if rtol:
            np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-13)
        else:
            np.testing.assert_array_equal(a, b)
    return f


def _ops_in(f):
    return {type(n.op).__name__ for n in f.maker.fgraph.apply_nodes}


def test_sort_argsort_axes_nan_and_ties():
    """Every axis of a matrix, axis=-1 and axis=None, NaN, +-0 and ties; argsort is read
    through a gather so the (float64) outputs are the indices themselves."""
    x = pt.dvector("x", shape=(9,))
    M = pt.dmatrix("M", shape=(5, 7))
    outs = [pt.sort(x), ar(9)[pt.argsort(x, kind="stable")],
            pt.sort(M, axis=0), pt.sort(M, axis=-1), pt.sort(M, axis=None),
            pt.take_along_axis(pt.ones((7, 1)) * ar(5), pt.argsort(M, axis=0, kind="stable").T, axis=1),
            pt.take_along_axis(pt.ones((5, 1)) * ar(7), pt.argsort(M, axis=-1, kind="stable"), axis=1),
            ar(35)[pt.argsort(M, axis=None, kind="stable")]]
    xv = np.array([3., np.nan, 1., 2., 1., -0., 0., np.nan, -5.])
    Mv = np.round(rng.normal(size=(5, 7)), 0)          # many ties
    Mv[1, 2] = Mv[3, 6] = np.nan
    f = same_as_py([x, M], outs, [xv, Mv])
    assert {"SortOp", "ArgSortOp"} <= _ops_in(f)
    assert missing_ops(f.maker.fgraph) == ([], [])
    out = f(xv, Mv)
    np.testing.assert_array_equal(out[1], np.argsort(xv, kind="stable"))
    np.testing.assert_array_equal(out[7], np.argsort(Mv, axis=None, kind="stable"))


@pytest.mark.parametrize("n", [1, 2, 17, 64, 257])
def test_long_rows_match_numpy_stable(n):
    """Merge passes over rows of odd and power-of-two lengths, default kind (quicksort)."""
    x = pt.dvector("x")
    v = np.floor(rng.normal(size=n) * 3)              # ties
    v[rng.integers(0, n, size=max(1, n // 10))] = np.nan
    f = pytensor.function([x], [pt.sort(x), ar(n)[pt.argsort(x)]], mode=MOJO_ND)
    s, i = f(v)
    np.testing.assert_array_equal(s, np.sort(v))
    np.testing.assert_array_equal(i, np.argsort(v, kind="stable"))
    w = rng.permutation(n).astype(float)               # no ties: every kind agrees
    np.testing.assert_array_equal(f(w)[1], np.argsort(w))


def test_3d_middle_axis():
    T = pt.dtensor3("T", shape=(3, 6, 4))
    outs = [pt.sort(T, axis=1), pt.sort(T, axis=-1) * 2.0]
    same_as_py([T], outs, [rng.normal(size=(3, 6, 4))])


def test_integer_input():
    """An int64 input and an integer data constant: sorted as values, output read as float."""
    k = pt.lvector("k", shape=(8,))
    c = pt.constant(np.array([5, -2, 7, 7, 0, -9], dtype="int64"))
    outs = [pt.sort(k) * 1.5, pt.sort(c) + pt.sum(pt.sort(k)) * 0.5, ar(6)[pt.argsort(c, kind="stable")]]
    same_as_py([k], outs, [rng.integers(-5, 5, size=8)])


def test_sort_gradient():
    """grad of sort: argsort of the argsort, then a gather (1-D) / advanced indexing (2-D)."""
    x = pt.dvector("x", shape=(11,))
    M = pt.dmatrix("M", shape=(4, 6))
    lp = (pt.sum(pt.sort(x) * ar(11)) + pt.sum(pt.sort(M, axis=1)[:, :3] ** 2)
          + pt.sort(M, axis=0)[-1].sum() + pt.sort(pt.exp(x))[0])
    ins = [x, M]
    f = same_as_py(ins, [lp, *pytensor.grad(lp, ins)], [rng.normal(size=11), rng.normal(size=(4, 6))], rtol=1e-13)
    assert "ArgSortOp" in _ops_in(f)


def _order_stat_model():
    import pymc as pm
    obs_min, obs_max = -1.3, 2.1
    with pm.Model() as m:
        mu = pm.Normal("mu", 0.0, 1.0)
        sigma = pm.HalfNormal("sigma", 1.0)
        z = pm.Normal("z", mu, sigma, shape=7)
        s = pt.sort(z)
        # the smallest and largest of the seven are observed with noise, plus a spacing prior
        pm.Potential("order_stats", pm.logp(pm.Normal.dist(s[0], 0.3), obs_min)
                     + pm.logp(pm.Normal.dist(s[-1], 0.3), obs_max)
                     - 0.5 * pt.sum((s[1:] - s[:-1] - 0.5) ** 2))
    return m


def test_order_statistics_model_matches_pymc():
    from sweep import check_vs_pymc, optimized_graph

    from pytensor_mojo.ndlinker import compile_model_capi
    model = _order_stat_model()
    fg, _ = optimized_graph(model)
    assert missing_ops(fg) == ([], [])
    assert {"SortOp", "ArgSortOp"} <= {type(n.op).__name__ for n in fg.apply_nodes}
    so, data, dim, _ = compile_model_capi(model, "t25_order_stats")
    chk = check_vs_pymc(model, so, "t25_order_stats", data, dim)
    print(chk)
    assert chk["n_points"] == 20 and chk["n_finite"] == 20, chk
    assert chk["match"], chk
