"""Phase 10: vectorized psi, erf, erfc, erfcx (pytensor_mojo.mojo_math).

Faster subset of bench/phase10_accuracy.py (which runs 10M points per function), against the
40-digit Decimal reference. Limits for x > 0 (psi) and all x (erf, erfc, erfcx): erf <= 1 ulp,
erfc <= 2 ulp including subnormal results in the deep tail, psi <= 4 ulp, erfcx <= 2 ulp including large x.
psi at negative x is checked in relative terms by tests/test_special.py (<= 2e-13 at least
1e-3 from the poles), the bound of the per-lane implementation it replaces.
"""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import phase10_accuracy as p10  # noqa: E402
import phase10_kernels as k10  # noqa: E402
from pymc.blocking import DictToArrayBijection, RaveledVars  # noqa: E402

from pytensor_mojo.ndlinker import MOJO_ND, CapiModel, compile_model_capi  # noqa: E402

LIMIT = {"erf": 1.0, "erfc": 2.0, "psi": 4.0, "erfcx": 2.0}


@pytest.mark.parametrize("name", list(LIMIT))
def test_accuracy_subset(name):
    rows = p10.measure(name, 10_000, workers=4)
    for r in rows:
        if r["set"].startswith("negative"):
            continue
        assert r["max_ulp"] <= LIMIT[name], r


def test_special_values():
    x = pt.dvector("x")
    f = pytensor.function([x], [pt.psi(x), pt.erf(x), pt.erfc(x), pt.erfcx(x)], mode=MOJO_ND)
    inf, nan = np.inf, np.nan
    xs = np.array([0.0, -0.0, -1.0, -2.0, -inf, inf, nan, 1.0, 2.0, 1e-310, -1e-310, 27.0, 28.0, -30.0, 5e-324])
    psi, erf, erfc, erfcx = f(xs)
    assert psi[0] == -inf and psi[1] == inf and np.isnan(psi[2]) and np.isnan(psi[3]) and np.isnan(psi[4])
    assert psi[5] == inf and np.isnan(psi[6]) and psi[9] == -inf and psi[14] == -inf
    np.testing.assert_allclose(psi[7:9], [-0.5772156649015329, 0.42278433509846713], rtol=2e-16)
    assert erf[0] == 0.0 and not np.signbit(erf[0]) and erf[1] == 0.0 and np.signbit(erf[1])
    assert erf[4] == -1.0 and erf[5] == 1.0 and np.isnan(erf[6]) and erf[11] == 1.0 and erf[13] == -1.0
    assert erf[9] > 0 and erf[10] < 0 and erf[14] > 0                     # subnormal inputs keep sign
    assert erfc[0] == 1.0 and erfc[1] == 1.0 and erfc[4] == 2.0 and erfc[5] == 0.0 and np.isnan(erfc[6])
    assert 0 < erfc[11] < 1e-300 and erfc[12] == 0.0 and erfc[13] == 2.0  # erfc(27) is subnormal
    np.testing.assert_allclose(erfc[11], float(p10.hp.erfc_D(27.0)), rtol=1e-3)
    assert erfcx[0] == 1.0 and erfcx[4] == inf and erfcx[5] == 0.0 and np.isnan(erfcx[6]) and erfcx[13] == inf


def test_libm_fallback_flag_switches_generated_source():
    code = ("import sys; sys.path.insert(0, '.');"
            "from pytensor_mojo import mojo_math as mm;"
            "print(mm.LIBM, *[mm.call(n, 'W', 'x') for n in ('psi', 'erf', 'erfc', 'erfcx')])")
    env = dict(os.environ, PYTENSOR_MOJO_LIBM="1")
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, env=env, capture_output=True, text=True).stdout
    assert out.split()[0] == "True" and "vpsi" in out and '"erf"' in out and '"erfc"' in out and "verfcx_libm" in out
    env["PYTENSOR_MOJO_LIBM"] = "0"
    out = subprocess.run([sys.executable, "-c", code], check=False, cwd=ROOT, env=env, capture_output=True, text=True).stdout
    assert out.split()[0] == "False" and all(s in out for s in ("spsi", "serf[", "serfc[", "serfcx["))


def test_erfcx_gradient_vs_c_backend():
    x = pt.dvector("x")
    cost = pt.sum(pt.erfcx(x) * pt.arange(1, 62))
    outs = [cost, pytensor.grad(cost, x)]
    xv = np.random.default_rng(5).uniform(-5, 30, 61)
    for a, b in zip(pytensor.function([x], outs, mode=MOJO_ND)(xv), pytensor.function([x], outs)(xv)):
        np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("builder", [k10.censored_normal, k10.probit], ids=["censored_normal", "probit"])
def test_erf_models_match_pymc(builder):
    """pm.Censored(Normal) emits erfc and erfcx (normal logcdf / logccdf); probit emits erfc."""
    model = builder(N=500)
    sym = "p10_" + builder.__name__
    so, data, dim, _ = compile_model_capi(model, sym)
    cm = CapiModel(so, sym, data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    ip = model.initial_point()
    info = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info
    rng = np.random.default_rng(42)
    for s in np.repeat([0.1, 0.5, 1.0, 2.0], 6):
        xv = rng.normal(scale=s, size=dim)
        rc, lp, g = cm(xv)
        p = DictToArrayBijection.rmap(RaveledVars(xv, info))
        if not np.isfinite(lpf(p)):   # invprobit rounds to exactly 0 or 1: PyMC gives -inf
            assert rc == 1 or lp == -np.inf
            continue
        assert rc == 0
        np.testing.assert_allclose(lp, lpf(p), rtol=1e-10)
        np.testing.assert_allclose(g, dlf(p), rtol=1e-10, atol=1e-9 * max(1.0, np.max(np.abs(dlf(p)))))
