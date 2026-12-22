"""Phase 1 census classification (bench/gallery/census.py) on synthetic records; no network."""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "gallery")]

import census  # noqa: E402


def nb(name, status="ok", mode="intercepted", **kw):
    return dict({"type": "notebook", "notebook": name, "mode": mode, "status": status, "section": "s", "wall_s": 10.0,
                     "budget_s": 1200.0}, **kw)


def call(name, i, backend, tier="A", wall=1.0, missing=(), match=True, **kw):
    return dict(type="call", notebook=name, call=i, backend=backend, tier=tier, status="ok", wall_s=wall,
                missing_ops=list(missing), logp_check={"match": match} if tier == "A" else None,
                kwargs={"chains": 4, "tune": 1000, "draws": 1000, "nuts_sampler": "pymc"}, **kw)


def test_failure_classes():
    ok = nb("a")
    assert census.failure_class(ok, None) is None
    dep = nb("a", "error", error_class="ModuleNotFoundError", error="ModuleNotFoundError: No module named 'foo'")
    assert census.failure_class(dep, nb("a", "error", "plain", error_class="ModuleNotFoundError")) == \
        "missing-dependency"
    legacy = nb("a", "error", error_class="ModuleNotFoundError", error="No module named 'pymc3'")
    assert census.failure_class(legacy, dict(legacy, mode="plain")) == "X-upstream"
    style = nb("a", "error", error_class="OSError", error="OSError: 'x.mplstyle' is not a valid package style")
    assert census.failure_class(style, None) == "data-unavailable"
    http = nb("a", "error", error_class="HTTPError", error="HTTP Error 404")
    assert census.failure_class(http, None) == "data-unavailable"
    api = nb("a", "error", error_class="AttributeError", error="'DataTree' object has no attribute 'squeeze'")
    assert census.failure_class(api, dict(api, mode="plain")) == "X-upstream"
    assert census.failure_class(api, nb("a", "ok", "plain")) == "harness-bug"
    assert census.failure_class(api, None) == "unconfirmed"
    assert census.failure_class(nb("a", "timeout"), None) == "timeout"
    assert census.failure_class(nb("a", "harness-error"), None) == "harness-bug"
    graphviz = nb("a", "error", error_class="CalledProcessError", error="failed to execute PosixPath('dot')")
    assert census.failure_class(graphviz, None) == "missing-dependency"
    gone = nb("a", "error", error_class="ModuleNotFoundError", error="No module named 'arviz.preview'")
    assert census.failure_class(gone, dict(gone, mode="plain")) == "X-upstream"
    recs = census.annotate([api, dict(api, mode="plain"), nb("b")])
    assert [r.get("failure_class") for r in recs] == ["X-upstream", None, None]


def test_tiers_ranking_and_projection():
    recs = [
        nb("ok_a"), nb("ok_a", mode="plain", wall_s=6.0),
        call("ok_a", 0, "pymc", wall=2.0), call("ok_a", 0, "nutpie", wall=1.0), call("ok_a", 0, "numpyro", wall=3.0),
        nb("needs_ops"), nb("needs_ops", mode="plain", wall_s=5.0),
        call("needs_ops", 0, "pymc", tier="B", missing=["Scan"]),
        call("needs_ops", 1, "pymc", tier="B", missing=["Scan", "Erfcx"]),
        nb("other"), nb("other", mode="plain", wall_s=5.0),
        call("other", 0, "pymc", tier="B", missing=["Erfcx"]),
        nb("bart"), nb("bart", mode="plain", wall_s=5.0),
        {"type": "call", "notebook": "bart", "call": 0, "backend": "notebook", "tier": "C", "status": "ok", "wall_s": 4.0, "kwargs": {}},
        nb("rot", "error", error_class="TypeError", error="hdi got an unexpected keyword", cell=7),
        nb("rot", "error", "plain", error_class="TypeError", error="hdi got an unexpected keyword", cell=7),
        call("rot", 0, "pymc"),
        nb("slow", "timeout"),
        nb("plots_only"), nb("plots_only", mode="plain", wall_s=2.0),
    ]
    by = {d["notebook"]: d for d in census.notebooks(recs)}
    assert {k: (v["tier"], v["failure"]) for k, v in by.items()} == {
        "ok_a": ("A", None), "needs_ops": ("B", None), "other": ("B", None), "bart": ("C", None),
        "rot": ("X", "X-upstream"), "slow": ("?", "timeout"), "plots_only": ("C", None)}
    assert by["rot"]["calls_tier"] == "A" and by["ok_a"]["logp_ok"] == 1
    rank = census.ranking(list(by.values()))
    assert [(r["op"], r["notebooks"], r["unblocks_alone"]) for r in rank] == [("Erfcx", 2, 1), ("Scan", 1, 0)]
    # ok_a: one rep = pymc 2 + nutpie 1 (+ Mojo taken as nutpie) + numpyro 3 (+ BlackJAX as numpyro) = 10 s;
    # 4 x 2000 draws, so the normalized run costs the same; overhead = plain 6 - handed-back pymc 2
    p = by["ok_a"]
    assert (p["sample1_s"], p["normalized1_s"], p["overhead_s"]) == (10.0, 10.0, 4.0)
    assert p["phase3_s"] == 4.0 + census.REPS * 20.0
    assert by["slow"]["projected_lower_bound"] and by["slow"]["phase3_s"] >= 1200.0
    # without a plain run, the plain wall is estimated: intercepted wall 10 - all backend walls 6
    # = overhead 4, plus the handed-back pymc call 2
    est = census.notebooks([nb("np"), call("np", 0, "pymc", wall=2.0), call("np", 0, "nutpie", wall=1.0),
                            call("np", 0, "numpyro", wall=3.0)])[0]
    assert (est["plain_status"], est["plain_wall_s"], est["overhead_s"]) == ("estimated", 6.0, 4.0)
    s = census.summary_numbers(list(by.values()))
    assert s["tiers"]["B"] == 2 and s["failures"]["X-upstream"] == 1


def test_tables_and_staleness(tmp_path):
    recs = [nb("ok_a"), nb("ok_a", mode="plain", wall_s=6.0), call("ok_a", 0, "pymc"),
            {"type": "data", "notebook": "ok_a", "source": "url", "url": "https://example.org/x.csv", "sha256": "ab" * 32,
                 "bytes": 10, "cache": "miss"}]
    census.write_tables(recs, tmp_path)
    assert census.stale(recs, tmp_path) == []
    assert "| tier A | 1 |" in (tmp_path / "gallery_census_summary.md").read_text()
    assert "https://example.org/x.csv" in (tmp_path / "gallery_census_data.md").read_text()
    (tmp_path / "gallery_census_ranking.md").write_text("old\n")
    assert census.stale(recs, tmp_path) == ["gallery_census_ranking.md"]


def _fake_capi(model, inject):
    """A stand-in for CapiModel that evaluates PyMC itself, then applies ``inject(g, g_ref)``."""
    from pymc.blocking import DictToArrayBijection
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    ip = model.initial_point()
    info = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info

    class Fake:
        def __init__(self, *a):
            pass

        def __call__(self, x):
            from pymc.blocking import RaveledVars
            pt = DictToArrayBijection.rmap(RaveledVars(x, info))
            g = np.asarray(dlf(pt), dtype=float).copy()
            return 0, float(lpf(pt)), inject(g)
    return Fake


def test_logp_check_nan_gradient_handling(monkeypatch):
    """PyMC's own dlogp can be NaN far from the initial point (HSGP-Boundary-Conditions): a
    backend that is NaN in the same coordinates matches; one that differs there does not."""
    import pymc as pm

    import pytensor_mojo.ndlinker as ndl
    sys.path.insert(0, str(ROOT / "bench" / "posteriordb"))
    import sweep
    with pm.Model() as m:
        a = pm.Normal("a", 0, 1, shape=3)
        pm.Normal("y", a.sum(), 1, observed=[0.5])
    # patch PyMC's dlogp to return NaN in coordinate 1, as the HSGP model does
    orig = m.compile_dlogp

    def compile_dlogp_nan(*a, **k):
        f = orig(*a, **k)
        return lambda pt: np.where(np.arange(3) == 1, np.nan, f(pt))
    monkeypatch.setattr(m, "compile_dlogp", compile_dlogp_nan)
    monkeypatch.setattr(ndl, "CapiModel", _fake_capi(m, lambda g: g))   # same NaN as PyMC
    chk = sweep.check_vs_pymc(m, None, "x", None, 3)
    assert chk["match"] and chk["n_nonfinite_grad"] == 20 and chk["mismatch"] == [], chk
    monkeypatch.setattr(ndl, "CapiModel", _fake_capi(m, lambda g: np.where(np.isnan(g), 0.0, g)))
    chk = sweep.check_vs_pymc(m, None, "x", None, 3)
    assert not chk["match"] and "non-finite entries differ" in chk["mismatch"][0], chk
