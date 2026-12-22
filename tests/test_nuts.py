"""Phase 2: NUTS via nuts-rs + Mojo C ABI vs nutpie (numba), fixed seeds, MC-error tolerances."""
import functools
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from nuts_bench.runners import (  # noqa: E402
    BIN,
    CAPI,
    assert_posteriors_agree,
    compile_nutpie,
    es8_constrained,
    es8_from_nutpie,
    nutpie_posterior,
    run_mojo,
    run_nutpie,
    summarize,
)
from pytensor_mojo import eight_schools_ref as es8  # noqa: E402
from pytensor_mojo import hlr_ref  # noqa: E402
from pytensor_mojo._paths import lib_name  # noqa: E402

pytestmark = pytest.mark.skipif(not BIN.exists(), reason="build sampler: cargo build --release")

SEED = 7


def compare(run, label, seed=SEED):
    """Ours against nutpie, ``run(seed) -> (sm, sn)``: means within a limit corrected for the
    number of values and sd within 20%, a miss retried once with a new seed for both samplers
    (``assert_posteriors_agree``, issue #77); R-hat < 1.01 and bulk ESS > 400 for ours on every
    run. Returns the agreeing ``(sm, sn)``."""
    def checked(s):
        sm, sn = run(s)
        for k in sm:
            assert sm[k]["rhat"] < 1.01, (label, s, k, sm[k])
            assert sm[k]["ess_bulk"] > 400, (label, s, k, sm[k])
        return sm, sn
    return assert_posteriors_agree(checked, seed, label=label)


@functools.cache
def es8_nutpie(seed):
    """nutpie's eight-schools summary and divergence count for ``seed`` (sampled once per seed)."""
    cm, _ = compile_nutpie(es8.build_model())
    tr, _ = run_nutpie(cm, chains=4, tune=1000, draws=1000, seed=seed)
    post, div, _ = nutpie_posterior(tr)
    return summarize(es8_from_nutpie(post)), div


def es8_run(lib, sym, data=None, first=None):
    """``run(seed)`` for ``compare``: samples ``sym`` with mojo-nuts against ``es8_nutpie(seed)``.
    ``first``: an ``(sm, sn)`` already sampled with ``SEED``, used instead of sampling again."""
    def run(seed):
        if first is not None and seed == SEED:
            return first
        r = run_mojo(lib, sym, chains=4, tune=1000, draws=1000, seed=seed, data=data)
        sn, div_n = es8_nutpie(seed)
        assert r["divergences"] <= max(20, 3 * div_n), (sym, seed, r["divergences"], div_n)
        return summarize(es8_constrained(r["draws"])), sn
    return run


def hlr_run(lib, sym, data, model, d, nutpie_divergences=True):
    """``run(seed)`` for ``compare``: hierarchical linear regression, ours and nutpie, no
    divergences in ours (nor in nutpie's with ``nutpie_divergences``)."""
    from phase2_nuts import hlr_constrained, hlr_from_nutpie
    cm, _ = compile_nutpie(model)

    def run(seed):
        r = run_mojo(lib, sym, chains=4, tune=1000, draws=1000, seed=seed, data=data)
        tr, _ = run_nutpie(cm, chains=4, tune=1000, draws=1000, seed=seed)
        post, div, _ = nutpie_posterior(tr)
        assert r["divergences"] == 0, (sym, seed, r["divergences"])
        assert not nutpie_divergences or div == 0, (sym, seed, div)
        return summarize(hlr_constrained(r["draws"], d["G"], d["K"])), summarize(hlr_from_nutpie(post))
    return run


def test_settings_match_nutpie_defaults():
    """The Rust driver's nuts-rs settings equal nutpie's Diag settings (except chains/tune/draws/seed)."""
    import json

    from nutpie import _lib
    nut = _lib.PyNutsSettings.Diag(1).as_dict()["settings"]
    r = run_mojo(CAPI / lib_name("es8"), "es8", chains=1, tune=10, draws=10)
    ours = r["settings"]
    for k in ("num_chains", "num_tune", "num_draws", "seed"):
        nut.pop(k); ours.pop(k)
    assert json.dumps(ours, sort_keys=True) == json.dumps(nut, sort_keys=True)


def test_low_rank_settings_match_nutpie_defaults():
    """--mass-matrix low-rank gives nutpie's LowRank settings (except chains/tune/draws/seed)."""
    import json

    from nutpie import _lib
    nut = _lib.PyNutsSettings.LowRank(1).as_dict()["settings"]
    r = run_mojo(CAPI / lib_name("es8"), "es8", chains=1, tune=10, draws=10,
                 extra=("--mass-matrix", "low-rank"))
    ours = r["settings"]
    for k in ("num_chains", "num_tune", "num_draws", "seed"):
        nut.pop(k); ours.pop(k)
    assert json.dumps(ours, sort_keys=True) == json.dumps(nut, sort_keys=True)


def test_rust_driver_draw_mass_matrix_is_nutpie_draw_diag():
    # --mass-matrix draw is nutpie's Diag settings with the gradient-based estimate off
    # (nutpie.sample(..., adaptation="draw_diag")); issue #29.
    import json

    from nutpie import _lib
    nut = _lib.PyNutsSettings.Diag(1).as_dict()["settings"]
    nut["adapt_options"]["mass_matrix_options"]["use_grad_based_estimate"] = False
    r = run_mojo(CAPI / lib_name("es8"), "es8", chains=1, tune=10, draws=10,
                 extra=("--mass-matrix", "draw"))
    ours = r["settings"]
    for k in ("num_chains", "num_tune", "num_draws", "seed"):
        nut.pop(k); ours.pop(k)
    assert json.dumps(ours, sort_keys=True) == json.dumps(nut, sort_keys=True)


def test_rust_driver_rejects_bad_mass_matrix_and_maxdepth():
    for args, msg in ((("--mass-matrix", "dense"), "diag, draw or low-rank"), (("--maxdepth", "0"), "maxdepth")):
        p = subprocess.run([str(BIN), "--lib", str(CAPI / lib_name("es8")), "--model", "es8", *args],
                           check=False, capture_output=True, text=True)
        assert p.returncode != 0 and msg in p.stderr, p.stderr


@pytest.fixture(scope="module")
def es8_runs():
    r = run_mojo(CAPI / lib_name("es8"), "es8", chains=4, tune=1000, draws=1000, seed=SEED)
    sn, div = es8_nutpie(SEED)
    return r, summarize(es8_constrained(r["draws"])), sn, div


def test_es8_posterior_matches_nutpie(es8_runs):
    _r, sm, sn, _div_n = es8_runs
    print({k: (round(sm[k]["mean"], 3), round(sn[k]["mean"], 3), round(sm[k]["ess_bulk"])) for k in sm})
    compare(es8_run(CAPI / lib_name("es8"), "es8", first=(sm, sn)), "es8")


def test_es8_divergences_comparable(es8_runs):
    r, _, _, div_n = es8_runs
    assert r["divergences"] <= max(20, 3 * div_n), (r["divergences"], div_n)  # < 0.5% of 4000 draws


def test_es8_known_posterior_ballpark(es8_runs):
    _, sm, _, _ = es8_runs
    # Reference values for non-centered eight schools: mu ~ 4.4 (sd ~3.3), tau ~ 3.6 (sd ~3.2)
    assert abs(sm["mu"]["mean"] - 4.4) < 0.5 and abs(sm["tau"]["mean"] - 3.6) < 0.5


def test_hlr_posterior_matches_nutpie_and_truth():
    d = hlr_ref.make_data()
    sm, _ = compare(hlr_run(CAPI / lib_name("hlr"), "hlr", hlr_ref.pack(d), hlr_ref.build_model(d), d), "hlr")
    assert abs(sm["sigma"]["mean"] - 0.8) < 0.03  # generating noise sd


def test_rust_driver_rejects_bad_symbol():
    p = subprocess.run([str(BIN), "--lib", str(CAPI / lib_name("es8")), "--model", "nope"],
                       check=False, capture_output=True, text=True)
    assert p.returncode != 0 and "nope_dim" in p.stderr


# ---------------------------------------------------------------- Phase 3: generated kernels
def _gen(model, name):
    from pytensor_mojo.ndlinker import compile_model_capi
    so, data, _dim, _ = compile_model_capi(model, name)
    return so, data


def test_generated_es8_posterior_matches_nutpie(es8_runs):
    # es8_runs only to share nutpie's seed-7 run (es8_nutpie is cached per seed)
    so, data = _gen(es8.build_model(), "es8gen")
    compare(es8_run(so, "es8gen", data), "es8gen")


def test_generated_hlr_posterior_matches_nutpie():
    d = hlr_ref.make_data()
    model = hlr_ref.build_model(d)
    so, data = _gen(model, "hlrgen")
    compare(hlr_run(so, "hlrgen", data, model, d, nutpie_divergences=False), "hlrgen")
