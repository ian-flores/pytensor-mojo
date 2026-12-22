"""Phase 2 verdicts (bench/gallery/correctness.py) on synthetic records; no network."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bench" / "gallery")]

import correctness  # noqa: E402

OK_PC = {"means_match": True, "max_z": 1.0, "worst_z": "a[0]", "max_z_sd": 1.0, "worst_sd": "a[0]", "match_mcse": True}


def rec(nb, call, backend, tier="A", status="ok", pc=None, pn=None, rhat=1.002, div=0, **kw):
    r = {"type": "call", "notebook": nb, "call": call, "backend": backend, "tier": tier, "status": status, "rhat_max": rhat,
             "divergences": div, "ess_bulk_min": 800.0, "logp_check": {"match": True}, "kwargs": {"chains": 4}}
    if pc is not None:
        r["posterior_check"] = pc
    if pn is not None:
        r["posterior_check_nutpie"] = pn
    r.update(kw)
    return r


def census(*calls):
    return [{"type": "call", "notebook": n, "call": c, "tier": "A", "backend": "pymc"} for n, c in calls]


def test_verdicts(monkeypatch):
    monkeypatch.setitem(correctness.KNOWN, "GLM-discrete-choice_models", "known backend bug")
    bad_mean = dict(OK_PC, means_match=False, max_z=7.0, worst_z="b[2]")
    recs = [
        rec("good", 0, "pymc"), rec("good", 0, "nutpie", pc=OK_PC), rec("good", 0, "mojo", pc=OK_PC, pn=OK_PC),
        rec("bad", 0, "pymc"), rec("bad", 0, "nutpie", pc=OK_PC), rec("bad", 0, "mojo", pc=bad_mean, pn=bad_mean),
        # PyMC is the outlier: ours agrees with nutpie, and nutpie disagrees with PyMC
        rec("outlier", 0, "pymc"), rec("outlier", 0, "nutpie", pc=bad_mean),
        rec("outlier", 0, "mojo", pc=bad_mean, pn=OK_PC),
        rec("mix", 0, "pymc", div=1), rec("mix", 0, "nutpie", pc=OK_PC, div=2),
        rec("mix", 0, "mojo", pc=OK_PC, pn=OK_PC, rhat=1.03, div=40),
        rec("GLM-discrete-choice_models", 0, "pymc"),
        rec("GLM-discrete-choice_models", 0, "mojo", status="blocked"),
        rec("logp", 0, "pymc", logp_check={"match": False, "mismatch": ["scale 1.0: coords [3]"]}),
        rec("logp", 0, "mojo", status="blocked"),
        rec("nowB", 0, "pymc", tier="B", missing_ops=["Foo"]),
        {"type": "notebook", "notebook": "gone", "status": "error"},
    ]
    cen = census(("good", 0), ("bad", 0), ("outlier", 0), ("mix", 0), ("GLM-discrete-choice_models", 0),
                 ("logp", 0), ("nowB", 0), ("gone", 3))
    vs = {(v["notebook"], v["call"]): v for v in correctness.verdicts(recs, cen)}
    assert vs[("good", 0)]["verdict"] == "pass"
    assert vs[("bad", 0)]["verdict"] == "fail" and vs[("bad", 0)]["reasons"] == ["mean z 7.0 (b[2])"]
    assert vs[("outlier", 0)]["verdict"] == "pass (nutpie)"
    mix = vs[("mix", 0)]
    assert mix["verdict"] == "fail" and mix["reasons"] == ["R-hat 1.030 (PyMC 1.002, nutpie 1.002)", "divergences 40 vs 2"]
    assert vs[("GLM-discrete-choice_models", 0)]["verdict"] == "known-bug"
    assert vs[("logp", 0)]["verdict"] == "logp-fail" and "coords [3]" in vs[("logp", 0)]["reasons"][0]
    assert vs[("nowB", 0)]["verdict"] == "not-tier-A"
    assert vs[("gone", 3)]["verdict"] == "not-reached"


def test_rhat_is_judged_against_the_baselines():
    bad_mean = dict(OK_PC, means_match=False, max_z=7.0, worst_z="b[2]")
    recs = [
        # a little over 1.01, but within RHAT_SLACK of the worse baseline: pass
        rec("near", 0, "pymc", rhat=1.006), rec("near", 0, "nutpie", pc=OK_PC, rhat=1.012),
        rec("near", 0, "mojo", pc=OK_PC, pn=OK_PC, rhat=1.026),
        # clearly worse than both baselines: fail
        rec("worse", 0, "pymc", rhat=1.006), rec("worse", 0, "nutpie", pc=OK_PC, rhat=1.012),
        rec("worse", 0, "mojo", pc=OK_PC, pn=OK_PC, rhat=1.06),
        # no baseline converges: the call cannot be judged
        rec("stuck", 0, "pymc", rhat=1.74), rec("stuck", 0, "nutpie", pc=bad_mean, rhat=1.53),
        rec("stuck", 0, "mojo", pc=bad_mean, pn=bad_mean, rhat=1.74),
        # PyMC converges but nutpie does not, and ours fails the same way: still a fail, labelled
        rec("shared", 0, "pymc", rhat=1.007), rec("shared", 0, "nutpie", pc=bad_mean, rhat=13.2),
        rec("shared", 0, "mojo", pc=bad_mean, pn=dict(OK_PC, max_z_sd=110.0), rhat=5.5),
        # PyMC's run errored: judge against nutpie
        rec("noref", 0, "pymc", status="error", rhat=None), rec("noref", 0, "nutpie", rhat=1.011),
        rec("noref", 0, "mojo", pn=OK_PC, rhat=1.0106),
        rec("noref_bad", 0, "pymc", status="error", rhat=None), rec("noref_bad", 0, "nutpie", rhat=1.002),
        rec("noref_bad", 0, "mojo", pn=bad_mean, rhat=1.002),
    ]
    vs = {v["notebook"]: v for v in correctness.verdicts(recs, census())}
    assert vs["near"]["verdict"] == "pass"
    assert vs["worse"]["verdict"] == "fail"
    assert vs["worse"]["reasons"] == ["R-hat 1.060 (PyMC 1.006, nutpie 1.012)"]
    assert vs["stuck"]["verdict"] == "unconverged"
    assert vs["shared"]["verdict"] == "fail (nutpie too)"
    assert vs["noref"]["verdict"] == "pass (nutpie)"
    assert vs["noref_bad"]["verdict"] == "fail"
    assert vs["noref_bad"]["reasons"][0].startswith("mean z 7.0 vs nutpie")
    assert "unconverged" in correctness.VERDICTS
    # logp matched, but the notebook timed out before our backend ran: not a logp failure
    recs = [rec("slow", 0, "pymc"), rec("slow", 0, "nutpie", pc=OK_PC),
            {"type": "notebook", "notebook": "slow", "status": "timeout"}]
    slow = correctness.verdicts(recs, census())[0]
    assert slow["verdict"] == "not-reached" and slow["reasons"] == ["notebook timeout before our backend ran"] and "fail (nutpie too)" in correctness.VERDICTS


def test_tables_and_staleness(tmp_path):
    recs = [rec("good", 0, "pymc"), rec("good", 0, "nutpie", pc=OK_PC), rec("good", 0, "mojo", pc=OK_PC, pn=OK_PC)]
    cen = census(("good", 0))
    correctness.write_tables(recs, tmp_path, cen)
    assert correctness.stale(recs, tmp_path, cen) == []
    assert "| pass | 1 |" in (tmp_path / "gallery_correctness_summary.md").read_text()
    assert "every call passed" in (tmp_path / "gallery_correctness_calls.md").read_text()
    (tmp_path / "gallery_correctness_notebooks.md").write_text("old\n")
    assert correctness.stale(recs, tmp_path, cen) == ["gallery_correctness_notebooks.md"]
