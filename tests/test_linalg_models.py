"""Phase 9 census models (bench/phase9_linalg.py): MvNormal, LKJ and exact GPs vs PyMC and nutpie.

logp / dlogp against PyMC on 20 points at rtol 1e-10, except gp_latent at 1e-8: its covariance
has jitter 1e-6 (cond about 1e7), and the justification is next to ``RTOL`` in
bench/phase9_linalg.py. The marginal GP and the LKJ MvNormal are also sampled and compared
with nutpie in the unconstrained space (means within 4.5 combined MCSE, sd within 20%).
"""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "bench" / "posteriordb")]
from nuts_bench.runners import BIN, compile_nutpie, summarize  # noqa: E402
from phase4_sampling import nutpie_unconstrained, run_nutpie_u  # noqa: E402
from phase9_linalg import MODELS, RTOL  # noqa: E402
from pytensor_mojo.ndcodegen import missing_ops  # noqa: E402
from pytensor_mojo.ndlinker import compile_model_capi  # noqa: E402
from sweep import check_vs_pymc, optimized_graph  # noqa: E402

_cache = {}


def _compiled(name):
    if name not in _cache:
        model = MODELS[name]()
        sym = f"t9_{name}"
        so, data, dim, _ = compile_model_capi(model, sym)
        _cache[name] = (model, sym, so, data, dim)
    return _cache[name]


@pytest.mark.parametrize("name", list(MODELS))
def test_model_matches_pymc(name):
    model = MODELS[name]()
    fg, _ = optimized_graph(model)
    assert missing_ops(fg) == ([], [])
    model, sym, so, data, dim = _compiled(name)
    chk = check_vs_pymc(model, so, sym, data, dim, rtol=RTOL[name])
    print(name, chk)
    assert chk["n_points"] == 20 and chk["n_finite"] == 20, chk
    assert chk["match"], chk


@pytest.mark.skipif(not BIN.exists(), reason="build sampler: pixi run build-sampler")
@pytest.mark.parametrize("name", ["gp_marginal", "mvn_lkj"])
def test_posterior_matches_nutpie(name):
    model, sym, so, data, dim = _compiled(name)
    from pytensor_mojo.sample import sample
    raw = sample(model, chains=4, tune=1000, draws=1000, seed=11, name=sym, return_raw=True)
    draws = np.stack([np.asarray(c["draws"]).reshape(c["n_draws"], raw["dim"]) for c in raw["chains"]])
    r = dict(draws=draws, divergences=sum(c["divergences"] for c in raw["chains"]))
    sm = summarize({"x": r["draws"]})
    cmn, _ = compile_nutpie(model)
    tr, _ = run_nutpie_u(cmn, model, 4, 11)
    sn = summarize({"x": nutpie_unconstrained(tr, model)})
    assert r["divergences"] <= max(20, 3 * int(tr["sample_stats"]["diverging"].values.sum()))
    for k in sm:
        a, b = sm[k], sn[k]
        se = np.hypot(a["mcse"], b["mcse"])
        print(name, k, f"mojo {a['mean']:.4f} nutpie {b['mean']:.4f} z {abs(a['mean'] - b['mean']) / se:.2f}")
        assert abs(a["mean"] - b["mean"]) < 4.5 * se, (name, k, a, b)
        assert abs(a["sd"] - b["sd"]) < 0.2 * b["sd"], (name, k, a, b)
        assert a["rhat"] < 1.01 and a["ess_bulk"] > 400, (name, k, a)
