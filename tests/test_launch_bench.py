"""Launch benchmarks: end-to-end time with compilation included, and large models."""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import launch_models  # noqa: E402

from nuts_bench.runners import BIN  # noqa: E402

needs_sampler = pytest.mark.skipif(not BIN.exists(), reason="build sampler: cargo build --release")


@pytest.mark.parametrize("name", ["poisson_glm", "hier_regression", "geo_mmm"])
def test_large_models_match_pymc_at_toy_size(name):
    from pymc.blocking import DictToArrayBijection, RaveledVars

    from pytensor_mojo.ndlinker import CapiModel, compile_model_capi
    model = launch_models.build(name, "tiny")
    so, data, dim, _ = compile_model_capi(model, "tlb_" + name)
    cm = CapiModel(so, "tlb_" + name, data)
    lpf, dlf = model.compile_logp(), model.compile_dlogp()
    ip = model.initial_point()
    info = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars}).point_map_info
    r = np.random.default_rng(3)
    for scale in (0.1, 0.5, 1.0):
        x = r.normal(scale=scale, size=dim)
        p = DictToArrayBijection.rmap(RaveledVars(x, info))
        rc, lp, g = cm(x)
        assert rc == 0
        np.testing.assert_allclose(lp, lpf(p), rtol=1e-10)
        gr = dlf(p)
        np.testing.assert_allclose(g, gr, rtol=1e-9, atol=1e-9 * max(1.0, np.max(np.abs(gr))))


def test_every_model_has_a_tiny_and_a_small_size():
    for name, (_, sizes) in launch_models.MODELS.items():
        assert {"tiny", "small"} <= set(sizes), name


def test_cold_env_isolates_every_compile_cache(tmp_path):
    import launch_bench
    base = {"PATH": "/bin", "PYTENSOR_FLAGS": "compiledir=/old,floatX=float64,base_compiledir=/shared"}
    env = launch_bench.cache_env(tmp_path, base=base)
    assert env["PYTENSOR_MOJO_CACHE"] == str(tmp_path / "mojo")
    assert env["NUMBA_CACHE_DIR"] == str(tmp_path / "numba")
    assert env["PYTENSOR_FLAGS"] == f"floatX=float64,base_compiledir={tmp_path / 'pytensor'}"
    assert env["PATH"] == "/bin"


@needs_sampler
@pytest.mark.parametrize("impl", ["mojo", "nutpie"])
def test_worker_times_compile_and_sampling_together(impl, tmp_path):
    import launch_bench
    rec = launch_bench.run_worker(impl, "poisson_glm", "tiny", tune=200, draws=200, chains=2, seed=5,
                                  cache_dir=tmp_path / "c", summary_path=tmp_path / "s.npz")
    assert rec["impl"] == impl and rec["model"] == "poisson_glm" and rec["size"] == "tiny"
    assert rec["chains"] == 2 and rec["draws"] == 200 and rec["tune"] == 200
    assert rec["fit_s"] > 0 and rec["process_s"] >= rec["fit_s"]
    assert rec["process_s"] >= rec["import_s"] + rec["build_model_s"] + rec["fit_s"]
    assert rec["min_ess"] > 20 and rec["max_rhat"] < 1.2
    assert rec["max_mcse_sd"] < 0.5
    s = np.load(tmp_path / "s.npz")
    assert s["mean"].shape == s["sd"].shape == (4,)
    assert list(s["names"]) == ["a", "b[0]", "b[1]", "b[2]"]


@needs_sampler
def test_second_run_reuses_the_compiled_model(tmp_path):
    import launch_bench
    kw = {"tune": 100, "draws": 100, "chains": 2, "seed": 5, "cache_dir": tmp_path / "c"}
    cold = launch_bench.run_worker("mojo", "poisson_glm", "tiny", **kw)
    warm = launch_bench.run_worker("mojo", "poisson_glm", "tiny", **kw)
    assert warm["fit_s"] < 0.6 * cold["fit_s"]


def test_posterior_gap_is_in_posterior_sd_units():
    import launch_bench
    a = {"names": np.array(["x", "y"]), "mean": np.array([1.0, 2.0]), "sd": np.array([0.5, 2.0])}
    b = {"names": np.array(["x", "y"]), "mean": np.array([1.1, 1.0]), "sd": np.array([0.5, 2.0])}
    assert launch_bench.posterior_gap(a, b) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        launch_bench.posterior_gap(a, dict(b, names=np.array(["x", "z"])))


def _rec(impl, cache, fit, **kw):
    base = {"impl": impl, "model": "poisson_glm", "size": "small", "cache": cache, "fit_s": fit, "process_s": fit + 3,
                "import_s": 2.5, "build_model_s": 0.5, "min_ess": 1000.0, "max_rhat": 1.001, "max_mcse_sd": 0.03,
                "divergences": 0, "tune": 1000, "draws": 1000, "chains": 4, "dim": 6}
    return dict(base, **kw)


def test_end_to_end_table_takes_the_median_and_compares_with_nutpie():
    import launch_bench
    recs = [_rec("mojo", "cold", 5.0), _rec("mojo", "cold", 7.0), _rec("mojo", "cold", 6.0),
            _rec("mojo", "warm", 1.0), _rec("nutpie", "cold", 12.0), _rec("nutpie", "warm", 3.0),
            _rec("pymc", "cold", 30.0), _rec("pymc", "warm", 9.0)]
    lines = launch_bench.end_to_end_table(recs).splitlines()
    assert lines[0] == "| Model | Sampler | First run (s) | Later runs (s) | Later runs vs nutpie |"
    assert "| Poisson regression, 10,000 rows | pytensor-mojo | 6.0 | 1.0 | 3.0x faster |" in lines
    assert "| | nutpie | 12.0 | 3.0 | |" in lines
    assert "| | PyMC | 30.0 | 9.0 | 3.0x slower |" in lines


def test_large_table_reports_time_and_sampling_quality():
    import launch_bench
    recs = [_rec("mojo", "warm", 100.0, size="large", draws=10_000, min_ess=20_000.0),
            _rec("nutpie", "warm", 450.0, size="large", draws=10_000, min_ess=18_000.0)]
    text = launch_bench.large_table(recs, gaps={"poisson_glm": 0.04})
    lines = text.splitlines()
    assert lines[0].startswith("| Model | Sampler | Total time | Min. ESS | ESS per second | Max. R-hat |")
    assert any(l.startswith("| Poisson regression, 1,000,000 rows | pytensor-mojo | 1 min 40 s | 20,000 | 200 | 1.001 |")
               and l.rstrip().endswith("| 4.5x faster |") for l in lines)
    assert any(l.startswith("| | nutpie | 7 min 30 s | 18,000 | 40 | 1.001 |") for l in lines)


def test_worker_cli_prints_one_json_record(tmp_path):
    if not BIN.exists():
        pytest.skip("sampler not built")
    r = subprocess.run([sys.executable, str(ROOT / "bench" / "launch_bench.py"), "worker", "--impl", "mojo",
                        "--model", "eight_schools", "--size", "tiny", "--tune", "100", "--draws", "100",
                        "--chains", "2", "--seed", "1"], check=False, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    assert rec["model"] == "eight_schools" and rec["fit_s"] > 0


def test_large_table_takes_the_median_of_repeated_runs():
    import launch_bench
    recs = [_rec("mojo", "cold", 100.0, size="large"), _rec("mojo", "cold", 140.0, size="large"),
            _rec("nutpie", "cold", 240.0, size="large")]
    lines = launch_bench.large_table(recs).splitlines()
    assert any("| pytensor-mojo | 2 min 0 s |" in l and l.rstrip().endswith("| 2.0x faster |") for l in lines)


def _experiment():
    return [
        _rec(impl, "cold", (20 + rep) * scale, model=model, size="large", chains=4, draws=10_000,
             source={"revision": "test"}, cpu="test", system="Linux", machine="x86_64", cpus=8, load_1min=rep + 0.5,
             blas_threads=1, rep=rep, seed=rep + 10, dim=1)
        for model in ("geo_mmm", "poisson_glm", "hier_regression")
        for rep in range(5)
        for impl, scale in (("mojo", 1), ("nutpie", 2))
    ]


def _write_records(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_large_report_checks_every_pair_and_uses_the_worst_gap(tmp_path, monkeypatch, capsys):
    import launch_bench as lb

    path = tmp_path / "server.jsonl"
    sums = tmp_path / "server_summaries"
    sums.mkdir()
    records = _experiment()
    _write_records(path, reversed(records))
    for r in records:
        name = f"{r['model']}_large_{r['impl']}_{r['seed']}.npz"
        mean = 0.25 if r["impl"] == "mojo" and r["rep"] == 2 else 0.0
        np.savez(sums / name, names=["a"], mean=[mean], sd=[1.0])
    report = lb.large_report(path)
    assert "test (Linux x86_64, 8 logical CPUs)" in report
    assert "0.50 to 4.50" in report
    assert report.count("| 5 | 20 s–24 s | 2.0x faster |") == 3
    assert report.count("0.25 posterior standard deviations") == 3
    monkeypatch.setattr(sys, "argv", ["launch_bench.py", "large-report", str(path)])
    lb.main()
    assert capsys.readouterr().out == report + "\n"
    missing = sums / "geo_mmm_large_mojo_12.npz"
    missing.unlink()
    with pytest.raises(SystemExit) as error:
        lb.main()
    output = capsys.readouterr()
    assert error.value.code == 2 and missing.name in output.err and not output.out
    np.savez(missing, names=["a"], mean=[np.nan], sd=[1.0])
    with pytest.raises(ValueError, match="posterior mean"):
        lb.large_report(path)
    for impl in ("mojo", "nutpie"):
        np.savez(sums / f"geo_mmm_large_{impl}_12.npz", names=["a", "b"], mean=[0, 1], sd=[1, 1])
    with pytest.raises(ValueError, match="expected 1 posterior"):
        lb.large_report(path)


@pytest.mark.parametrize("change,error", [
    ({"seed": 11}, "duplicate"),
    ({"source": {"revision": "other"}}, "benchmark source"),
    ({"seed": 99}, "unpaired"),
    ({"cpu": "other"}, "separate file"),
    ({"system": "Darwin"}, "separate file"),
    ({"impl": "pymc"}, "unexpected"),
    ({"blas_threads": 2}, "blas_threads"),
    ({"cache": "warm"}, "cache"),
    ({"dim": 2}, "inconsistent dimensions"),
    ({"chains": 2}, "chains"),
    ({"tune": 50}, "tune"),
    ({"draws": 1000}, "draws"),
    ({"size": "tiny"}, "size"),
    ({"fit_s": 0}, "fit_s"),
    ({"max_rhat": np.nan}, "max_rhat"),
    ({"min_ess": np.inf}, "min_ess"),
    ({"divergences": None}, "divergences"),
    ({"max_mcse_sd": -1}, "max_mcse_sd"),
])
def test_large_report_rejects_incompatible_fits_before_loading_summaries(tmp_path, change, error):
    import launch_bench as lb

    path = tmp_path / "large.jsonl"
    records = _experiment()
    records[0].update(change)
    _write_records(path, records)
    with pytest.raises(ValueError, match=error):
        lb.large_report(path)


@pytest.mark.parametrize("drop", [1, 2, 10, 30])
def test_large_report_rejects_incomplete_experiments(tmp_path, drop):
    import launch_bench as lb

    path = tmp_path / "large.jsonl"
    _write_records(path, _experiment()[drop:])
    with pytest.raises(ValueError, match="geo_mmm mojo: need at least 5"):
        lb.large_report(path)
