"""Issue #24: boolean-mask indexing (x[mask], set/inc_subtensor with a mask).

A constant mask (built from NumPy data) is turned into ``np.nonzero`` integer indices before
code generation (``fusion_rewrites.const_mask_to_index``), so the gather / scatter paths apply.
A mask computed from model variables has a data-dependent size and still raises.
Values and gradients against the C backend at rtol 1e-12; the PyMC model at rtol 1e-10.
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

rng = np.random.default_rng(24)
DATA = np.array([1.0, np.nan, 2.0, 3.0, np.nan, 0.5, -1.0, np.nan])
OBS = ~np.isnan(DATA)


def same_as_c(ins, outs, vals):
    f = pytensor.function(ins, outs, mode=MOJO_ND)
    g = pytensor.function(ins, outs)
    for a, b in zip(f(*vals), g(*vals)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13)


def _captured(ins, outs):
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndlinker import QUERY, _Capture
    _Capture.sink.clear()
    pytensor.function(ins, outs, mode=Mode(_Capture(), QUERY))
    return _Capture.sink[-1]


def test_1d_constant_mask_get_and_grad():
    x = pt.dvector("x", shape=(8,))
    y = x[OBS]                                 # x[~np.isnan(data)]
    cost = ((y - DATA[OBS]) ** 2).sum() + pt.exp(x[~OBS]).sum()
    same_as_c([x], [y, cost, pytensor.grad(cost, x)], [rng.normal(size=8)])


def test_set_and_inc_subtensor_with_constant_mask():
    """Imputation pattern: fill the missing slots of the data with free values."""
    v = pt.dvector("v", shape=(3,))
    w = pt.dvector("w", shape=(8,))
    full = pt.set_subtensor(pt.as_tensor(np.nan_to_num(DATA))[~OBS], v)
    inc = pt.inc_subtensor(w[OBS], 2.0 * w[OBS])
    cost = (full ** 2 * np.arange(1.0, 9.0)).sum() + (inc ** 3).sum()
    same_as_c([v, w], [full, inc, cost, *pytensor.grad(cost, [v, w])],
              [rng.normal(size=3), rng.normal(size=8)])


def test_2d_mask_and_mask_on_one_axis():
    M = pt.dmatrix("M", shape=(4, 5))
    m2 = rng.random((4, 5)) > 0.4
    cols = np.array([True, False, True, True, False])
    a = M[m2]                                  # every dim masked: flattened 1-D gather
    b = M[:, cols]                             # mask on one axis after a slice
    c = M[np.array([False, True, False, True])]   # row mask
    cost = (a ** 2).sum() + pt.log1p(pt.exp(b)).sum() + (c * np.arange(10.0).reshape(2, 5)).sum()
    same_as_c([M], [a, b, c, cost, pytensor.grad(cost, M)], [rng.normal(size=(4, 5))])


def test_set_subtensor_2d_mask():
    M = pt.dmatrix("M", shape=(3, 4))
    m2 = np.array([[True, False, False, True], [False, False, True, False], [True, True, False, False]])
    v = pt.dvector("v", shape=(int(m2.sum()),))
    out = pt.set_subtensor(M[m2], v) * 2.0
    same_as_c([M, v], [out, *pytensor.grad((out ** 2).sum(), [M, v])],
              [rng.normal(size=(3, 4)), rng.normal(size=int(m2.sum()))])


def test_all_false_and_all_true_masks():
    x = pt.dvector("x", shape=(5,))
    cost = x[np.zeros(5, bool)].sum() + (x[np.ones(5, bool)] ** 2).sum()
    same_as_c([x], [cost, pytensor.grad(cost, x)], [rng.normal(size=5)])


def test_constant_mask_leaves_missing_ops_empty():
    from pytensor_mojo.ndcodegen import missing_ops
    x = pt.dvector("x", shape=(8,))
    M = pt.dmatrix("M", shape=(2, 4))
    cost = (x[OBS] ** 2).sum() + pt.set_subtensor(x[~OBS], 1.0).sum() + M[OBS.reshape(2, 4)].sum()
    fg = _captured([x, M], [cost, *pytensor.grad(cost, [x, M])])
    assert missing_ops(fg) == ([], [])


def test_data_dependent_mask_reported_and_raises():
    from pytensor_mojo.ndcodegen import missing_ops
    x = pt.dvector("x", shape=(6,))
    fg = _captured([x], x[x > 0].sum())
    assert "AdvancedSubtensor[data-dependent bool mask]" in missing_ops(fg)[0]
    with pytest.raises(NotImplementedError, match="data-dependent bool mask"):
        pytensor.function([x], x[x > 0].sum(), mode=MOJO_ND)


def test_hand_written_missing_data_model_matches_pymc():
    """Missing-data regression written by hand with masks on constant data (no auto-imputation)."""
    pm = pytest.importorskip("pymc")
    from pymc.blocking import DictToArrayBijection, RaveledVars

    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    r = np.random.default_rng(7)
    n = 30
    xcov = r.normal(size=n)
    y = 1.0 + 2.0 * xcov + r.normal(scale=0.5, size=n)
    xcov[r.choice(n, 6, replace=False)] = np.nan          # missing covariate values
    obs = ~np.isnan(xcov)
    with pm.Model() as model:
        mu_x = pm.Normal("mu_x", 0.0, 1.0)
        sd_x = pm.HalfNormal("sd_x", 1.0)
        x_miss = pm.Normal("x_miss", mu_x, sd_x, shape=int((~obs).sum()))
        x_full = pt.set_subtensor(pt.as_tensor(np.nan_to_num(xcov))[~obs], x_miss)
        pm.Normal("x_obs", mu_x, sd_x, observed=xcov[obs])
        a = pm.Normal("a", 0.0, 2.0)
        b = pm.Normal("b", 0.0, 2.0)
        s = pm.HalfNormal("s", 1.0)
        eta = a + b * x_full
        pm.Normal("y_obs_part", eta[obs], s, observed=y[obs])      # gather with a mask
        pm.Normal("y_miss_part", eta[~obs], s, observed=y[~obs])
    so, data, dim, _ = compile_model_capi(model, "boolmask_missing")
    cm = CapiModel(so, "boolmask_missing", data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    ip = model.initial_point()
    info = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info
    rng2 = np.random.default_rng(42)
    for sc in np.repeat([0.1, 0.5, 1.0, 2.0], 5):
        q = rng2.normal(scale=sc, size=dim)
        p = DictToArrayBijection.rmap(RaveledVars(q, info))
        rc, lp, g = cm(q)
        lp_ref, g_ref = lpf(p), dlf(p)
        assert rc == 0
        np.testing.assert_allclose(lp, lp_ref, rtol=1e-10)
        np.testing.assert_allclose(g, g_ref, rtol=1e-10, atol=1e-9 * max(1.0, np.max(np.abs(g_ref))))
