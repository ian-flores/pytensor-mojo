"""#28: graphs whose shapes are known only at run time, and pm.Data that changes size.

Each case is compared with PyTensor's default (C) backend at rtol 1e-12, or with PyMC.
Cases that stay unsupported must fail with a message naming the workaround.
"""
import pathlib
import sys

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import MOJO_ND, CapiModel, compile_model_capi  # noqa: E402
from pytensor_mojo.sample import find_sampler, sample  # noqa: E402

try:
    find_sampler()
    HAVE_SAMPLER = True
except FileNotFoundError:
    HAVE_SAMPLER = False

rng = np.random.default_rng(28)


def same_as_c(ins, outs, vals):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)
    return f


def no_missing(ins, outs):
    fg = pytensor.function(ins, outs, mode=MOJO_ND).maker.fgraph
    assert missing_ops(fg) == ([], [])


# ------------------------------------------------------------------ (b) Reshape
def test_reshape_target_from_input_shape():
    x = pt.dvector("x")
    out = x.reshape((x.shape[0] // 2, 2)) * 2.0
    f = same_as_c([x], [out], [rng.normal(size=8)])
    np.testing.assert_allclose(f(np.arange(6.0))[0], np.arange(6.0).reshape(3, 2) * 2.0)
    no_missing([x], [out])


def test_reshape_constant_target_with_minus_one_on_runtime_input():
    x = pt.dvector("x")
    M = pt.dmatrix("M")
    same_as_c([x, M], [x.reshape((-1, 2)) * 2.0, M.reshape((-1,)) + 1.0, M.T.reshape((-1,)) + 0.0],
              [rng.normal(size=8), rng.normal(size=(3, 4))])


def test_reshape_target_from_int_input_and_gradient():
    x = pt.dvector("x")
    n = pt.lscalar("n")
    xs = pt.dvector("xs", shape=(12,))
    cost = (x.reshape((x.shape[0] // 2, 2)) ** 2 * pt.arange(2.0)).sum()
    same_as_c([x, n, xs], [x.reshape((n, -1)) + 1.0, xs.reshape((n, -1, 2)) + 1.0, cost, pytensor.grad(cost, x)],
              [rng.normal(size=12), 3, rng.normal(size=12)])


def test_reshape_size_mismatch_is_an_error():
    x = pt.dvector("x")
    n = pt.lscalar("n")
    f = pytensor.function([x, n], x.reshape((n, 2)) + 1.0, mode=MOJO_ND)
    np.testing.assert_allclose(f(np.arange(6.0), 3), np.arange(6.0).reshape(3, 2) + 1.0)
    with pytest.raises(ValueError, match="status"):
        f(np.arange(6.0), 4)


def test_reshape_target_from_float_data_names_the_workaround():
    x = pt.dvector("x")
    k = pt.dscalar("k")
    out = x.reshape((pt.cast(k, "int64"), -1)) + 1.0
    with pytest.raises(NotImplementedError, match="Reshape.*static shape"):
        pytensor.function([x, k], out, mode=MOJO_ND)


# ------------------------------------------------------------------ (c) set / inc_subtensor
def test_inc_subtensor_symbolic_scalar_index():
    xs = pt.dvector("xs", shape=(8,))
    x = pt.dvector("x")
    M = pt.dmatrix("M", shape=(4, 3))
    i = pt.lscalar("i")
    outs = [pt.set_subtensor(xs[i], 0.0) * 2.0, pt.inc_subtensor(xs[i], 5.0) * 2.0,
            pt.set_subtensor(M[i], pt.arange(3.0)) + 0.0, pt.inc_subtensor(M[1:, i], 1.0) + 0.0,
            pt.set_subtensor(x[x.shape[0] - 1], 7.0) + 0.0]
    for iv in (2, -1, 0):
        same_as_c([xs, x, M, i], outs, [rng.normal(size=8), rng.normal(size=5), rng.normal(size=(4, 3)), iv])
    no_missing([xs, x, M, i], outs)


def test_inc_subtensor_slices_with_runtime_bounds():
    """Already supported before #28 (docs: limitations, Indexing); kept as a regression test."""
    xs = pt.dvector("xs", shape=(8,))
    x = pt.dvector("x")
    i = pt.lscalar("i")
    same_as_c([xs, x, i], [pt.set_subtensor(xs[i:], 0.0) * 2.0, pt.set_subtensor(x[: x.shape[0] - 1], 1.0) * 2.0,
                           pt.inc_subtensor(x[1:], x[:-1]) * 2.0], [rng.normal(size=8), rng.normal(size=6), 3])


def test_inc_subtensor_index_out_of_range_is_an_error():
    xs = pt.dvector("xs", shape=(4,))
    i = pt.lscalar("i")
    f = pytensor.function([xs, i], pt.set_subtensor(xs[i], 0.0) * 2.0, mode=MOJO_ND)
    with pytest.raises(ValueError, match="status"):
        f(np.ones(4), 4)
    with pytest.raises(ValueError, match="status"):
        f(np.ones(4), -5)


def test_inc_subtensor_index_from_float_data_names_the_workaround():
    xs = pt.dvector("xs", shape=(8,))
    k = pt.dscalar("k")
    out = pt.set_subtensor(xs[pt.cast(k, "int64")], 0.0) * 2.0
    with pytest.raises(NotImplementedError, match="IncSubtensor.*(constant|integer expression)"):
        pytensor.function([xs, k], out, mode=MOJO_ND)


# ------------------------------------------------------------------ (d) index arrays of rank > 1
def test_rank2_index_array_with_runtime_shape():
    xs = pt.dvector("xs", shape=(8,))
    W = pt.dmatrix("W")
    idx = pt.lmatrix("idx")
    r = pt.lvector("r")
    c = pt.lmatrix("c")
    v = pt.dmatrix("v")
    I = np.array([[0, 1], [1, 2], [7, -1]])
    outs = [xs[idx] * 2.0, pt.inc_subtensor(xs[idx], 1.0) * 2.0, pt.set_subtensor(xs[idx], 3.0) * 2.0,
            pt.inc_subtensor(xs[idx], v) * 1.0, W[r[:, None], c] + 0.0, W[c, 1] + 0.0]
    same_as_c([xs, W, idx, r, c, v], outs,
              [rng.normal(size=8), rng.normal(size=(5, 4)), I, np.array([0, 4, 2]),
               np.array([[0, 3], [1, 1], [2, 0]]), rng.normal(size=(3, 2))])
    # index arrays that broadcast at run time (one of extent 1)
    same_as_c([W, r, c], [W[r[:, None], c] + 0.0],
              [rng.normal(size=(5, 4)), np.array([4]), np.array([[0, 3], [1, 1], [2, 0]])])
    no_missing([xs, W, idx, r, c, v], outs)


def test_rank2_index_gradient_runtime():
    a = pt.dvector("a")
    idx = pt.lmatrix("idx")
    cost = (pt.exp(a[idx]) * pt.arange(2.0)).sum()
    same_as_c([a, idx], [cost, pytensor.grad(cost, a)], [rng.normal(size=5), np.array([[0, 1], [1, 4], [4, 4]])])


# ------------------------------------------------------------------ (e) fused mat-vecs at run time
def test_matvec_with_runtime_inner_dim():
    """X @ b with K unknown at compile time used to fail with 'runtime K in fused rowdot'."""
    X = pt.dmatrix("X")
    b = pt.dvector("b")
    y = pt.dvector("y")
    lp = -0.5 * ((y - X @ b) ** 2).sum()
    same_as_c([X, b, y], [lp, pytensor.grad(lp, b), pytensor.grad(lp, X)],
              [rng.normal(size=(20, 3)), rng.normal(size=3), rng.normal(size=20)])


@pytest.mark.parametrize("shape", [(None, 3), (20, 3)])
def test_column_dot_of_input_matrix(shape):
    """X.T @ r fused into a loop over rows: the transpose of an input used to be read before it
    was computed (KeyError MatrixTranspose.0)."""
    X = pt.dmatrix("X", shape=shape)
    b = pt.dvector("b")
    y = pt.dvector("y")
    lp = -0.5 * ((y - X @ b) ** 2).sum()
    same_as_c([X, b, y], [lp, pytensor.grad(lp, b)], [rng.normal(size=(20, 3)), rng.normal(size=3), rng.normal(size=20)])


# ------------------------------------------------------------------ (a) + headline: pm.Data that changes size
def _regression(n):
    X = rng.normal(size=(n, 2))
    return X, X @ np.array([1.5, -2.0]) + rng.normal(scale=0.5, size=n)


def _data_model(X1, y1, coords=False):
    with pm.Model(coords={"obs": np.arange(len(y1))} if coords else None) as m:
        X = pm.Data("X", X1, dims=("obs", "k") if coords else None)
        y = pm.Data("y", y1, dims="obs" if coords else None)
        b = pm.Normal("b", 0, 10, shape=2)
        if coords:
            u = pm.Normal("u", 0, 1, dims="obs")
            pm.Normal("obs_y", X @ b + 0.3 * u, 1.0, observed=y, dims="obs")
        else:
            pm.Normal("obs_y", X @ b, 1.0, observed=y, shape=X.shape[0])
    return m


@pytest.mark.parametrize("coords", [False, True])
def test_compile_model_capi_freezes_pm_data(coords):
    """compile_model_capi on a model with pm.Data / mutable dims, as sample() does: it used to
    fail with 'runtime K in fused rowdot' or a bare AssertionError."""
    X1, y1 = _regression(20)
    m = _data_model(X1, y1, coords)
    for n in (20, 35):
        X2, y2 = _regression(n)
        with m:
            pm.set_data({"X": X2, "y": y2}, coords={"obs": np.arange(n)} if coords else None)
        so, data, dim, _ = compile_model_capi(m, f"pm_rt_{int(coords)}_{n}")
        point = {"b": np.array([0.3, -0.2])}
        if coords:
            point["u"] = rng.normal(size=n)
        q = np.concatenate([np.atleast_1d(point[v.name]) for v in m.value_vars])
        assert dim == q.size
        rc, lp, g = CapiModel(so, f"pm_rt_{int(coords)}_{n}", data)(q)
        assert rc == 0
        np.testing.assert_allclose(lp, m.compile_logp()(point), rtol=1e-10)
        np.testing.assert_allclose(g, m.compile_dlogp()(point), rtol=1e-10, atol=1e-12)


def test_value_var_without_static_shape_names_the_workaround():
    """A free variable whose shape neither its type nor the initial point gives (a stand-in
    model: PyMC itself resolves every shape it can)."""
    from pytensor_mojo.ndlinker import value_shapes

    class Stub:
        value_vars = (pt.dvector("u"),)

        def initial_point(self):
            raise ValueError("shape depends on a value only known while sampling")

    with pytest.raises(NotImplementedError, match="value vars need static shapes.*u.*freeze_dims_and_data"):
        value_shapes(Stub())


@pytest.mark.skipif(not HAVE_SAMPLER, reason="build sampler: pixi run build-sampler")
def test_sample_after_set_data_changes_size():
    """The #28 headline: sample, pm.set_data with a different number of rows, sample again."""
    X1, y1 = _regression(50)
    m = _data_model(X1, y1, coords=True)
    i1 = sample(m, chains=2, tune=400, draws=400, random_seed=1)
    assert i1.posterior["u"].shape == (2, 400, 50)
    X2, y2 = _regression(300)
    with m:
        pm.set_data({"X": X2, "y": y2}, coords={"obs": np.arange(300)})
    i2 = sample(m, chains=2, tune=400, draws=400, random_seed=1)
    assert i2.posterior["u"].shape == (2, 400, 300)
    assert i2.observed_data["obs_y"].shape == (300,)
    # b | data is Gaussian here (u is a Gaussian nuisance): its exact posterior mean
    S = 1.0 + 0.09                     # marginal variance of obs_y given b
    prec = X2.T @ X2 / S + np.eye(2) / 100.0
    mean = np.linalg.solve(prec, X2.T @ y2 / S)
    sd = np.sqrt(np.diag(np.linalg.inv(prec)))
    got = i2.posterior["b"].mean(("chain", "draw")).values
    assert np.all(np.abs(got - mean) < 4 * sd / np.sqrt(200)), (got, mean, sd)
