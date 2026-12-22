"""Gallery harness (bench/gallery): interception, records, data cache, published tables.

These tests use tiny synthetic notebooks and need no network and no pymc-examples checkout.
The nbclient test runs only where nbclient and jupytext are installed (``pixi run -e gallery``);
the test that reads the pinned notebooks skips unless ``.cache/pymc-examples`` exists.
"""
import io
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GAL = ROOT / "bench" / "gallery"
sys.path[:0] = [str(ROOT), str(GAL)]

import datacache  # noqa: E402
import harness  # noqa: E402
import published  # noqa: E402

SAMPLER = ROOT / "sampler" / "target" / "release" / "mojo-nuts"

# fields every sampled (notebook, call, backend, rep) record carries (plan section 4.5)
CALL_FIELDS = {"type", "notebook", "kind", "call", "cell", "backend", "rep", "status", "kwargs", "model", "tier",
               "env_id", "loadavg_before"}
OK_FIELDS = {"wall_s", "sample_s", "ess_bulk_min", "ess_tail_min", "rhat_max", "divergences", "grad_evals",
             "ess_bulk_per_s", "peak_rss_mb", "loadavg_after"}


def code(src):
    return {"cell_type": "code", "source": src, "outputs": [], "metadata": {}}


def notebook(*cells):
    return {"cells": [{"cell_type": "markdown", "source": "# synthetic", "metadata": {}}, *cells],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


SETUP = code("%matplotlib inline\nimport numpy as np\nimport pymc as pm\n"
             "y = np.random.default_rng(0).normal(1.0, 2.0, 40)")
MODEL = code("with pm.Model(coords={'g': ['a', 'b']}) as m:\n"
             "    mu = pm.Normal('mu', 0, 5, dims='g')\n"
             "    s = pm.HalfNormal('s', 3)\n"
             "    pm.Deterministic('d', mu[0] - mu[1])\n"
             "    pm.Normal('y', mu.sum(), s, observed=y)\n"
             "    idata = pm.sample(200, tune=200, chains=2, target_accept=0.9, random_seed=3)")
AFTER = code("assert idata.posterior['mu'].shape == (2, 200, 2)\nresult = float(idata.posterior['s'].mean())")


def run(nb, tmp_path, **cfg):
    out = tmp_path / "r.jsonl"
    config = dict(notebook="synthetic", out=str(out), **cfg)
    recs, err = harness.run_inprocess(nb, config)
    lines = [json.loads(ln) for ln in out.read_text().splitlines()]
    return recs, err, lines


def test_interception_records_and_hands_back_trace(tmp_path):
    recs, err, lines = run(notebook(SETUP, MODEL, AFTER), tmp_path, backends=["pymc"])
    assert err is None, err
    assert len(lines) == len(recs)
    env = [r for r in lines if r["type"] == "env"]
    assert len(env) == 1 and "id" in env[0]["env"] and "packages" in env[0]["env"]
    assert "hostname" not in json.dumps(env[0]).lower()
    calls = [r for r in lines if r["type"] == "call"]
    assert [r["backend"] for r in calls] == ["pymc"]
    r = calls[0]
    assert CALL_FIELDS <= set(r) and OK_FIELDS <= set(r), set(CALL_FIELDS | OK_FIELDS) - set(r)
    assert r["status"] == "ok" and r["cell"] == 2 and r["call"] == 0 and r["kind"] == "pm.sample"
    kw = r["kwargs"]
    assert (kw["draws"], kw["tune"], kw["chains"], kw["target_accept"], kw["random_seed"]) == (200, 200, 2, 0.9, 3)
    assert r["model"]["free_rvs"] == ["mu", "s"]
    # deterministics are kept in the per-element summary (published tables report them)
    assert {"mu[a]", "mu[b]", "s", "d"} <= set(r["summary"])
    assert r["grad_evals"] > 0 and r["sample_s"] > 0


def test_non_nuts_call_is_tier_c_and_not_rerun(tmp_path):
    cell = code("with pm.Model() as m2:\n"
                "    k = pm.Poisson('k', 3.0)\n"
                "    pm.Normal('z', k, 1.0, observed=[2.0, 3.0])\n"
                "    tr = pm.sample(100, tune=100, chains=1, random_seed=1)\n")
    _recs, err, lines = run(notebook(SETUP, cell), tmp_path, backends=["pymc", "mojo", "nutpie"],
                           check_c_kernels=False)
    assert err is None, err
    calls = [r for r in lines if r["type"] == "call"]
    assert {r["tier"] for r in calls} == {"C"}
    assert "Metropolis" in calls[0]["reason"]
    by = {r["backend"]: r for r in calls}
    assert by["notebook"]["status"] == "ok"
    assert by["mojo"]["status"] == "na" and by["nutpie"]["status"] == "na"


def test_fit_and_smc_are_recorded_and_run_once(tmp_path):
    cell = code("with pm.Model() as m3:\n"
                "    a = pm.Normal('a', 0, 1)\n"
                "    pm.Normal('w', a, 1, observed=y[:10])\n"
                "    approx = pm.fit(200, progressbar=False, random_seed=1)\n"
                "    smc = pm.sample_smc(50, chains=1, progressbar=False, random_seed=1)\n"
                "assert approx is not None and smc is not None")
    _recs, err, lines = run(notebook(SETUP, cell), tmp_path, backends=["pymc", "mojo"], check_c_kernels=False)
    assert err is None, err
    calls = [r for r in lines if r["type"] == "call"]
    assert [(r["kind"], r["backend"], r["status"], r["tier"]) for r in calls] == [
        ("pm.fit", "notebook", "ok", "C"), ("pm.sample_smc", "notebook", "ok", "C")]
    assert calls[0]["kwargs"]["n"] == 200


def test_patches_are_removed_after_run(tmp_path):
    import pymc as pm
    before = pm.sample
    run(notebook(SETUP), tmp_path, backends=["pymc"])
    assert pm.sample is before


@pytest.mark.skipif(not SAMPLER.exists(), reason="sampler not built")
def test_mojo_backend_checks_logp_and_posterior(tmp_path):
    _recs, err, lines = run(notebook(SETUP, MODEL, AFTER), tmp_path, backends=["pymc", "mojo"])
    assert err is None, err
    by = {r["backend"]: r for r in lines if r["type"] == "call"}
    assert by["pymc"]["tier"] == "A" and by["pymc"]["missing_ops"] == []
    chk = by["mojo"]["logp_check"]
    assert chk["match"] and chk["n_points"] == 20 and chk["rtol"] == 1e-10
    assert by["mojo"]["status"] == "ok", by["mojo"]
    pc = by["mojo"]["posterior_check"]
    assert pc["n_compared"] == 3 and pc["means_match"], pc
    assert by["mojo"]["kwargs"]["target_accept"] == 0.9


# ---------------------------------------------------------------- data cache
def test_data_cache_pinned_checkout_and_urls(tmp_path, monkeypatch):
    ex = tmp_path / "pymc-examples" / "examples" / "data"
    ex.mkdir(parents=True)
    (ex / "tiny.csv").write_text("a,b\n1,2\n")
    seen = []
    cache = datacache.DataCache(tmp_path / "cache", tmp_path / "pymc-examples", "abc123", on_record=seen.append)
    undo = datacache.install(cache)
    try:
        import pandas as pd
        import pymc as pm
        df = pd.read_csv(pm.get_data("tiny.csv"))
        assert df.to_dict("list") == {"a": [1], "b": [2]}
        assert seen[-1]["source"] == "pinned-checkout" and seen[-1]["pinned_sha"] == "abc123"

        calls = []

        def fake_urlopen(url, timeout=None):
            calls.append(url)
            return io.BytesIO(b"x\n7\n")
        monkeypatch.setattr(datacache.urllib.request, "urlopen", fake_urlopen)
        url = "https://example.org/data/x.csv"
        assert pd.read_csv(url)["x"].tolist() == [7]
        assert pd.read_csv(url)["x"].tolist() == [7]            # second read: cache hit
        assert calls == [url]
        assert [r["cache"] for r in seen[-2:]] == ["miss", "hit"]
        idx = json.loads((tmp_path / "cache" / "index.json").read_text())
        sha = idx[url]["sha256"]
        assert (tmp_path / "cache" / "blobs" / sha).read_bytes() == b"x\n7\n"
        # pm.get_data for a file not in the checkout goes through the URL cache
        pm.get_data("other.csv")
        assert calls[-1].endswith("/other.csv")
    finally:
        undo()
    off = datacache.DataCache(tmp_path / "cache2", offline=True)
    with pytest.raises(FileNotFoundError):
        off.fetch_url("https://example.org/missing.csv")


# ---------------------------------------------------------------- published tables
OLD = """            mean     sd  hdi_3%  hdi_97%  mcse_mean  mcse_sd  ess_bulk  ess_tail  r_hat
mu[a]      1.20  0.300   0.640    1.760      0.005    0.004    3500.0    2900.0    1.0
sigma[x, y]  2.10  0.200   1.700    2.500      0.003    0.002    4000.0    3000.0    1.0"""
NEW = """                     mean    sd eti89_lb eti89_ub
difference of means     1  0.43     0.32      1.7
effect size          0.64  0.29     0.18      1.1"""


def test_parse_published_summaries():
    old = published.parse_summary_text(OLD)
    assert set(old) == {"mu[a]", "sigma[x, y]"}
    assert old["mu[a]"]["mean"] == 1.2 and old["mu[a]"]["mcse_mean"] == 0.005 and old["mu[a]"]["_dec"] == 2
    new = published.parse_summary_text(NEW)
    assert set(new) == {"difference of means", "effect size"} and new["difference of means"]["_dec"] == 0
    assert published.parse_summary_text("   a  b\n0  1  2") is None
    nb = notebook(code("az.summary(idata)"))
    nb["cells"][1]["outputs"] = [{"output_type": "execute_result", "data": {"text/plain": OLD}, "metadata": {}}]
    assert published.summaries_in_notebook(nb)[0]["cell"] == 1


def test_compare_published():
    rows = published.parse_summary_text(OLD)
    ours = {"mu[a]": {"mean": 1.21, "sd": 0.3, "mcse_mean": 0.005}, "sigma[x, y]": {"mean": 2.5, "sd": 0.2, "mcse_mean": 0.003}}
    c = published.compare(rows, ours)
    assert c["n_compared"] == 2 and not c["match"] and c["bad"] == ["sigma[x, y]"]
    ours["sigma[x, y]"]["mean"] = 2.1
    assert published.compare(rows, ours)["match"]


def test_published_checks_assign_tables_to_preceding_call():
    recs = [{"type": "call", "notebook": "nb", "call": 0, "cell": 2, "backend": "pymc",
                 "summary": {"mu[a]": {"mean": 1.2, "sd": 0.3, "mcse_mean": 0.005}}},
            {"type": "call", "notebook": "nb", "call": 1, "cell": 5, "backend": "pymc",
                 "summary": {"mu[a]": {"mean": 9.0, "sd": 0.3, "mcse_mean": 0.005}}}]
    nb = notebook(*[code("pass") for _ in range(6)])
    nb["cells"][3]["outputs"] = [{"output_type": "execute_result", "data": {"text/plain": OLD}, "metadata": {}}]
    out = harness.published_checks("nb", recs, nb)
    assert [(o["call"], o["match"]) for o in out] == [(0, True)]


# ---------------------------------------------------------------- table and preparation
def test_table_rows_and_tiers():
    recs = [{"type": "notebook", "notebook": "nb1", "status": "ok"},
            {"type": "call", "notebook": "nb1", "call": 0, "tier": "A", "backend": "pymc", "status": "ok", "sample_s": 2.0,
                 "ess_bulk_per_s": 100.0, "logp_check": {"match": True}, "missing_ops": []},
            {"type": "call", "notebook": "nb1", "call": 0, "tier": "A", "backend": "mojo", "status": "ok", "sample_s": 0.5,
                 "ess_bulk_per_s": 400.0, "logp_check": {"match": True}, "posterior_check": {"match": True}},
            {"type": "call", "notebook": "nb1", "call": 1, "tier": "B", "backend": "pymc", "status": "ok", "sample_s": 1.0,
                 "missing_ops": ["Scan"]},
            {"type": "notebook", "notebook": "nb2", "status": "error", "error_class": "ImportError"}]
    md = harness.table(recs)
    row1 = next(ln for ln in md.splitlines() if ln.startswith("| nb1 "))
    assert "| 2 (1/1/0) | B |" in row1 and "`Scan`" in row1 and "| 1/1 | 1/1 |" in row1
    assert "3.00 / 100" in row1 and "0.50 / 400" in row1
    row2 = next(ln for ln in md.splitlines() if ln.startswith("| nb2 "))
    assert "| X |" in row2
    assert "summary" not in harness.slim({"summary": {}, "a": 1})


def test_strip_magics():
    assert harness.strip_magics("%matplotlib inline\nx = 1\n  !ls") == "pass\nx = 1\n  pass"
    assert harness.strip_magics("%%time\nx = 1") is None


def test_prepare_inserts_setup_and_maps_cells():
    pytest.importorskip("nbformat")
    import nbformat
    nb = nbformat.from_dict(notebook(code("x = 1"), code(""), code("y = 2")))
    nb2, cfg = harness.prepare(nb, {"notebook": "t", "out": "/dev/null"})
    assert "intercept" in nb2.cells[0].source
    # execution count n -> original cell index: setup is 1, then cells 1 and 3 (cell 2 is empty)
    assert cfg["cell_map"] == [None, 1, 3]


def test_nbclient_runs_synthetic_notebook(tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("jupytext")
    pytest.importorskip("ipykernel")
    import nbformat
    path = tmp_path / "synthetic.ipynb"
    path.write_text(json.dumps(notebook(SETUP, MODEL, AFTER)))
    out = tmp_path / "r.jsonl"
    nb, _cfg = harness.prepare(harness.read_notebook(path), {"notebook": "synthetic", "out": str(out),
                                                                "backends": ["pymc"]})
    nb_out, err = harness.run_nbclient(nb, tmp_path, budget=600)
    assert err is None, err
    nbformat.validate(nb_out)
    calls = [json.loads(ln) for ln in out.read_text().splitlines() if '"type": "call"' in ln]
    assert len(calls) == 1 and calls[0]["cell"] == 2 and calls[0]["status"] == "ok"


@pytest.mark.skipif(not harness.available(), reason="pymc-examples not cached (harness.py --fetch)")
def test_pinned_checkout_has_the_pilot_notebooks():
    import notebooks as NB
    sha = (ROOT / ".cache" / "pymc-examples.sha")
    if sha.exists():
        assert sha.read_text().strip() == NB.PINNED_SHA
    for nb in NB.PILOT:
        j = json.loads((harness.EXAMPLES / nb.path).read_text())
        assert any(c["cell_type"] == "code" for c in j["cells"]), nb.id


def test_timing_repeats_calls_and_hands_back_original_shape(tmp_path):
    recs, err, _ = run(notebook(SETUP, MODEL, AFTER), tmp_path, backends=["pymc"],
                       timing_reps=2, as_written_only=True)
    assert err is None, err
    calls = [r for r in recs if r["type"] == "call"]
    assert [(r["call"], r["rep"], r["kwargs"]["random_seed"]) for r in calls] == [(0, 0, 100), (0, 1, 101)]
    assert all(r["setting"] == "notebook" and r["sample_s"] > 0 for r in calls)
