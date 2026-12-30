"""posteriordb ports (bench/posteriordb/models.py) through ndcodegen vs PyMC.

By default a fast subset of small models is compiled and its logp / dlogp checked against
PyMC at rtol 1e-10 (or the port's documented ``rtol``) on 20 points (no sampling). Set ``PYTENSOR_MOJO_POSTERIORDB_FULL=1`` to
run the whole sweep, including sampling and the comparison with the reference draws.

The posteriordb files are read from ``.cache/posteriordb`` (or ``$POSTERIORDB_PATH``); fetch
them with ``python bench/posteriordb/sweep.py --fetch``. Tests skip when they are absent, so
no network access is needed at test time.
"""
import importlib.util
import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PDB = ROOT / "bench" / "posteriordb"
sys.path[:0] = [str(ROOT), str(PDB)]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M = _load("models", PDB / "models.py")
sweep = _load("pdb_sweep", PDB / "sweep.py")

# small models that exercise the sweep's new ops and the broadcast fix
FAST = [
    "eight_schools-eight_schools_noncentered",   # baseline: already supported
    "wells_data-wells_dist",                     # IncSubtensor (gradient of beta[i])
    "low_dim_gauss_mix-low_dim_gauss_mix",       # ordered transform: CumOp, stepped Subtensor, Second
    "dogs-dogs",                                 # All over a 2-D bool array
    "nes_logit_data-nes_logit_model",            # length-1 view q[1:] in a fused loop
    "gp_pois_regr-gp_regr",                      # Cholesky, SolveTriangular, diag ops (Phase 9)
    "gp_pois_regr-gp_pois_regr",                 # latent GP, jitter 1e-10: checked at the port's rtol 1e-6
]
FULL = os.environ.get("PYTENSOR_MOJO_POSTERIORDB_FULL", "0") == "1"
# Scan posteriors (Phase 11): forward scans and their reverse-scan gradients
SCAN = [
    "arma-arma11",
    "garch-garch11",
    "hmm_example-hmm_example",                   # also Split, CAReduce[OR], N-d Join
    # ODE ports (fixed-step RK4 in a Scan): about 8 s and 6 s to compile since #26 (was 38 s
    # for one_comp, nearly all in PyTensor's local_greedy_distributor on the gradient body)
    "hudson_lynx_hare-lotka_volterra",
    "one_comp_mm_elim_abs-one_comp_mm_elim_abs",
]


def _need(name):
    if not M.available(name):
        pytest.skip(f"posteriordb data for {name} not cached (python bench/posteriordb/sweep.py --fetch)")


@pytest.mark.parametrize("name", FAST)
def test_fast_subset_matches_pymc(name):
    _need(name)
    r = sweep.run_one(name, do_sample=False)
    assert r["missing_tensor"] == [] and r["missing_scalar"] == [], r
    assert r["compiles"], r.get("compile_error")
    chk = r["pymc_check"]
    assert chk["n_points"] == 20 and chk["n_finite"] == 20, chk
    assert chk["match"], chk


@pytest.mark.parametrize("name", SCAN)
def test_scan_posteriors_match_pymc(name):
    test_fast_subset_matches_pymc(name)


def test_hierarchical_excluded_from_reference_sampling():
    assert len(M.HIERARCHICAL) == 10 and M.HIERARCHICAL.keys().isdisjoint(M.MODELS)
    name, port = next(iter(M.HIERARCHICAL.items()))
    with pytest.raises(ValueError, match="lack reference draws"):
        sweep.run_one(name, port=port)


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """Exercise checkpointing without fitting models or downloading data."""
    path = tmp_path / "pilot.json"
    calls = []

    def run_one(name, *, do_sample, seed, reps):
        calls.append(name)
        row = {"posterior": name, "family": "test", "dim": 1, "compiles": True, "missing_tensor": [], "missing_scalar": [],
                   "matches_pymc": True, "pymc_check": {"match": True}}
        if do_sample:
            timing = {"sampler_s": 1, "sampler_s_runs": [1] * reps}
            row.update(mojo=timing, nutpie=timing, speedup=1, matches_reference=False)
        return row

    def run(*args, names=FAST[:2]):
        monkeypatch.setattr(sys, "argv", ["sweep.py", "--models", ",".join(names), "--out", str(path), *args])
        sweep.main()
        return json.loads(path.read_text())

    monkeypatch.setattr(M, "available", lambda name: True)
    monkeypatch.setattr(sweep, "run_one", run_one)
    return run, path, calls


def test_summary_distinguishes_skipped_and_failed_reference_checks(pilot):
    run, _, _ = pilot
    skipped = run("--no-sample")["results"]
    skipped[0]["matches_reference"] = None
    assert "no completed reference comparisons" in sweep.summary(skipped)
    checked = run()["results"]
    assert "0/2 match the reference posterior" in sweep.summary(checked)
    checked[0]["matches_reference"] = True
    assert "1/2 match the reference posterior" in sweep.summary(checked + skipped)


def test_resume_after_interruption(pilot, monkeypatch):
    run, path, calls = pilot
    run_one = sweep.run_one

    def interrupt(name, **kwargs):
        if name == FAST[1]:
            raise KeyboardInterrupt
        return run_one(name, **kwargs)

    monkeypatch.setattr(sweep, "run_one", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run()
    saved = json.loads(path.read_text())["results"]
    assert [r["posterior"] for r in saved] == FAST[:1]
    monkeypatch.setattr(sweep, "run_one", run_one)
    assert run("--resume")["results"][0] == saved[0]
    assert calls == FAST[:2]  # a complete measurement can disagree with the reference
    run()
    assert calls == FAST[:2] * 2  # a fresh invocation replaces previous records


def test_resume_retries_failed_records_without_losing_later_rows(pilot):
    run, path, calls = pilot
    doc = run("--resume")
    doc["results"][0]["mojo"] = {"error": "interrupted"}
    path.write_text(json.dumps(doc))
    rows = run("--resume")["results"]
    assert calls == FAST[:2] + FAST[:1]
    assert rows[1] == doc["results"][1] and "error" not in rows[0]["mojo"]


def test_resume_rejects_incompatible_metadata_and_preserves_checkpoint(pilot):
    run, path, calls = pilot
    run("--no-sample")
    run("--no-sample", "--resume")
    original = path.read_bytes()
    for args in [[], ["--no-sample", "--seed", "2"], ["--no-sample", "--reps", "1"]]:
        with pytest.raises(ValueError, match="incompatible"):
            run("--resume", *args)
    with pytest.raises(ValueError, match="other posteriors"):
        run("--resume", "--no-sample", names=FAST[:1])
    with pytest.raises(TypeError):
        sweep._write_json(path, {"not_json": object()})
    assert calls == FAST[:2] and path.read_bytes() == original


def test_merge_remains_an_explicit_partial_replacement(pilot):
    run, _, calls = pilot
    before = run()
    after = run("--merge", "--no-sample", names=FAST[:1])
    assert after["meta"] == before["meta"]
    assert "mojo" not in after["results"][0] and after["results"][1] == before["results"][1]
    with pytest.raises(SystemExit):
        run("--merge", "--resume")
    assert calls == FAST[:2] + FAST[:1]


@pytest.mark.parametrize("name", list(M.HIERARCHICAL))
def test_hierarchical_radon_matches_pymc(name):
    if not (M.pdb_root() / "data" / "data" / "radon_mn.json.zip").exists():
        pytest.skip("Minnesota radon data not cached (python bench/posteriordb/sweep.py --fetch)")
    info = M.posterior_info(name)
    assert info["reference_posterior_name"] is None
    result = sweep.run_one(name, do_sample=False, port=M.HIERARCHICAL[name])
    assert result["dim"] == sum(info["dimensions"].values())
    assert result["matches_pymc"], result
    chk = result["pymc_check"]
    assert chk["n_points"] == chk["n_finite"] == 20 and chk["n_nonfinite_grad"] == 0, chk


@pytest.mark.skipif(not FULL, reason="set PYTENSOR_MOJO_POSTERIORDB_FULL=1 for the full sweep")
@pytest.mark.parametrize("name", list(M.MODELS))
def test_full_sweep(name):
    _need(name)
    r = sweep.run_one(name, do_sample=True)
    if r["missing_tensor"] or r["missing_scalar"]:
        pytest.skip(f"unsupported ops: {r['missing_tensor'] + r['missing_scalar']}")
    assert r["matches_pymc"], r.get("pymc_check")
    why = M.MODELS[name].ref_mismatch
    if why and not r["mojo"]["match"]:
        pytest.xfail(f"port differs from the Stan model: {why}")
    assert r["mojo"]["match"], r["mojo"]


@pytest.mark.parametrize("operation", ["--resume", "--merge"])
@pytest.mark.parametrize("change", ["legacy", "revision", "source_sha256", "sampler_sha256", "packages"])
def test_source_mismatch_preserves_all_rows(pilot, operation, change):
    run, path, calls = pilot
    doc = run()
    if change == "legacy":
        del doc["meta"]["source"]
    else:
        doc["meta"]["source"][change] = "previous"
    path.write_text(json.dumps(doc))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="incompatible"):
        run(operation)
    assert calls == FAST[:2]
    assert path.read_bytes() == original


def test_archive_fingerprint_tracks_edits_but_ignores_outputs(tmp_path):
    bench = tmp_path / "bench" / "posteriordb"
    bench.mkdir(parents=True)
    source = bench / "models.py"
    source.write_text("a = 0")
    first = sweep.benchmark_source.snapshot(tmp_path)
    assert first["revision"] is None
    (bench / "results.json").write_text("{}")
    assert sweep.benchmark_source.snapshot(tmp_path) == first
    source.write_text("a = 1")
    assert sweep.benchmark_source.snapshot(tmp_path)["source_sha256"] != first["source_sha256"]


def test_change_during_fit_keeps_last_good_checkpoint(pilot, monkeypatch):
    run, path, calls = pilot
    source = sweep.benchmark_source.snapshot()
    snapshots = iter([source, source, dict(source, revision="changed")])
    monkeypatch.setattr(sweep.benchmark_source, "snapshot", lambda: next(snapshots))
    with pytest.raises(ValueError, match="changed during the run"):
        run()
    assert calls == FAST[:2]
    assert [r["posterior"] for r in json.loads(path.read_text())["results"]] == FAST[:1]
