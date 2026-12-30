"""Benchmark reporting should not silently mix protocols or publish failed fits."""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "bench" / "gallery")]
import launch_bench as lb  # noqa: E402
import simd_sweep  # noqa: E402
import timing  # noqa: E402


def test_single_thread_measures_median_rate_and_reports_divergences():
    record = {
        "impl": "mojo",
        "model": "geo_mmm",
        "cpu": "test",
        "system": "Linux",
        "size": "small",
        "chains": 1,
        "tune": 1000,
        "draws": 4000,
        "blas_threads": 1,
        "load_1min": 0.2,
        "compile_s": 1.5,
        "min_ess": 200,
        "divergences": 1,
    }
    runs = [dict(record, sample_s=t) for t in (4, 2, 20)]
    report = lb.single_table(runs)
    assert "| 3 | 1.500 | 50 | 4.000 (2.000–20.000) | 3 |" in report
    for key in ("chains", "tune", "draws", "blas_threads", "cpu"):
        with pytest.raises(ValueError):
            lb.single_table([*runs, dict(record, sample_s=7, **{key: 2})])


def test_large_repetitions_use_per_run_rates_and_worst_diagnostics():
    a = {
        "impl": "mojo",
        "model": "poisson_glm",
        "size": "large",
        "chains": 4,
        "tune": 1000,
        "draws": 10000,
        "min_ess": 800,
        "fit_s": 40,
        "max_rhat": 1.012,
        "max_mcse_sd": 0.15,
        "divergences": 3,
    }
    b = dict(a, fit_s=20, min_ess=1000, max_rhat=1.001, max_mcse_sd=0.02, divergences=0)
    assert "| 30 s | 800 | 35 | 1.012 | 0.150 | 3 | 2 | 20 s–40 s |" in lb.large_table([a, b])
    with pytest.raises(ValueError):
        lb.large_table([a, dict(b, draws=500)])


def test_normalized_gallery_runs_replace_positional_draws_and_preserve_original_settings():
    kw = {"chains": 1, "tune": 20, "cores": 1, "random_seed": 9, "target_accept": 0.91}
    rounds = list(timing.rounds((10,), kw, 2, False))
    assert [r[0] for r in rounds] == ["notebook"] * 2 + ["normalized"] * 2
    assert [r[3]["random_seed"] for r in rounds] == [100, 101, 100, 101]
    assert rounds[0][2] == (10,) and "draws" not in rounds[0][3]
    assert rounds[-1][2] == ()
    assert rounds[-1][3] == {
        "chains": 4,
        "cores": 4,
        "tune": 1000,
        "draws": 1000,
        "random_seed": 101,
        "target_accept": 0.91,
    }
    assert kw["random_seed"] == 9
    assert list(timing.rounds((10,), kw, 2, True)) == rounds[:2]


def test_gallery_table_requires_a_complete_passing_set():
    rows = [
        {
            "type": "call",
            "notebook": "example",
            "call": 1,
            "backend": b,
            "setting": "normalized",
            "rep": i,
            "timing_reps": 2,
            "status": "ok",
            "logp_check": {"match": True},
            "posterior_check": {"match": True},
            "rhat_max": 1.005,
            "sample_s": i + 1,
            "wall_s": i + 3,
            "ess_bulk_per_s": 100,
            "env_id": "one",
        }
        for b in timing.BACKENDS
        for i in (0, 1)
    ]
    text = timing.table(rows)
    assert text.count("| 2 | 100 (100–100) | 1.5 (1–2) | 3.5 (3–4) |") == 4
    for bad in (
        {"timing_reps": 3},
        {"rhat_max": 1.03},
        {"status": "error"},
        {"logp_check": {"match": False}},
        {"posterior_check": {"match": False}},
        {"throttled": True},
        {"env_id": "two"},
    ):
        assert "| mojo |" not in timing.table(rows[:-1] + [dict(rows[-1], **bad)])
    assert "missing or duplicate" in timing.table(rows[:-1])
    assert "missing or duplicate" in timing.table(rows + [rows[0]])
    notebook = {"type": "notebook", "status": "ok", "notebook": "example"}
    report = timing.table(rows + [notebook], {"example": [1, 2]})
    assert report.count("no timing records") == 3
    assert "example / 2 (normalized)" in report


def test_simd_sweep_keeps_unroll_and_lane_counts_separate():
    doc = {
        "host": {"cpu": "test"},
        "runs": [{"model": "hlr", "width": 4, "unroll": u, "us": [2, 10, 3]} for u in (2, 4)],
    }
    table = simd_sweep.table(doc)
    assert "| hlr | 4 | 2 | 3.000 | 2.000–10.000 |" in table
    assert "| hlr | 4 | 4 | 3.000 | 2.000–10.000 |" in table


def test_avx2_only_protocol_requires_matching_linux_cpus(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(simd_sweep.platform, "machine", lambda: "x86_64")
    flags = "flags\t: avx avx2 fma\n"
    monkeypatch.setattr(pathlib.Path, "read_text", lambda self: flags)
    simd_sweep.require_avx2_only()
    flags += "flags : avx2 avx512f\n"
    with pytest.raises(ValueError, match="without avx512f"):
        simd_sweep.require_avx2_only()
    for flags in ("", "flags : avx fma", "flags : avx2_missing"):
        with pytest.raises(ValueError, match="requires avx2"):
            simd_sweep.require_avx2_only()
    monkeypatch.setattr(simd_sweep.platform, "machine", lambda: "aarch64")
    with pytest.raises(ValueError, match="x86-64"):
        simd_sweep.require_avx2_only()


@pytest.mark.parametrize("failure", [{"match": False}, {"n_finite": 19}, {"n_nonfinite_grad": 1}])
def test_simd_pymc_check_saves_failures_and_exits_nonzero(tmp_path, monkeypatch, failure):
    import json

    path = tmp_path / "checks.json"
    check = {"model": "poisson", "width": 8, "unroll": 2, "n_points": 20, "n_finite": 20,
             "match": True, "n_nonfinite_grad": 0, **failure}
    monkeypatch.setattr(sys, "argv", ["simd_sweep.py", "--check-pymc", "--out", str(path)])
    monkeypatch.setattr(simd_sweep, "check_pymc", lambda *args: {"checks": [check]})
    with pytest.raises(SystemExit, match="poisson"):
        simd_sweep.main()
    assert json.loads(path.read_text())["checks"] == [check]


def test_resume_keeps_matching_seeds_and_refuses_incompatible_workloads(tmp_path):
    from types import SimpleNamespace

    from baselines.run import completed

    from nuts_bench.runners import cpu_name

    cpu = cpu_name()
    source = {"revision": "test"}
    path = tmp_path / "cold.jsonl"
    record = {
        "model": "geo_mmm",
        "size": "small",
        "source": source,
        "impl": "mojo",
        "seed": 4,
        "cpu": cpu,
        "chains": 1,
        "tune": 1000,
        "draws": 4000,
        "blas_threads": 1,
    }
    lb._append(path, record)
    assert lb._checkpoints(path, 1, 1000, 4000, "small", 3, source) == {("geo_mmm", "mojo", 4)}
    with pytest.raises(ValueError, match="incompatible"):
        lb._checkpoints(path, 4, 1000, 4000, "small", 3, source)
    lb._append(path, record)
    with pytest.raises(ValueError, match="duplicate"):
        lb._checkpoints(path, 1, 1000, 4000, "small", 3, source)
    args = SimpleNamespace(model="eight_schools", chains=4, tune=1000, draws=10000, size=None)
    host = {"cpu": cpu, "os": "Linux", "cores_logical": 8, "python": "3.12"}
    old = {
        "machine": host,
        "source": source,
        "model": args.model,
        "sampler": "stan",
        "size": None,
        "seed": 1,
        "blas_threads": "1",
        "chains": 4,
        "tune": 1000,
        "draws": 10000,
    }
    assert completed([old], args, host, source) == {("eight_schools", "stan", "1", 1)}
    with pytest.raises(ValueError, match="duplicate"):
        completed([old, old], args, host, source)
    with pytest.raises(ValueError, match="different host"):
        completed([old], args, dict(host, cpu="another"), source)
    with pytest.raises(ValueError, match="different dataset"):
        completed([dict(old, size={"N": 50})], args, host, source)


@pytest.mark.parametrize("width,unroll", [(4, 2), (16, 4)])
def test_simd_unroll_chunk_boundary_and_remainders(monkeypatch, width, unroll):
    """A full unrolled chunk, leftover vectors and scalar tail must each run exactly once."""
    import numpy as np
    import pytensor
    import pytensor.tensor as pt

    from pytensor_mojo import ndcodegen as nd
    from pytensor_mojo.ndlinker import MOJO_ND

    monkeypatch.setattr(nd, "UNROLL", unroll)
    build = nd.build_library

    def tuned(fgraph, name, **kwargs):
        return build(fgraph, name, simd=width, **kwargs)

    monkeypatch.setattr("pytensor_mojo.ndlinker.build_library", tuned)
    x = pt.dvector()
    y = x * x + x
    fn = pytensor.function([x], [y, y.sum()], mode=MOJO_ND)
    for n in [0, 1, width - 1, width * unroll - 1, width * unroll, 3 * width * unroll + width + 3]:
        a = np.arange(n, dtype=np.float64)
        result, total = fn(a)
        np.testing.assert_array_equal(result, a * a + a)
        assert total == (a * a + a).sum()


@pytest.mark.parametrize("prior", [{}, {"source": {"revision": "old"}}])
def test_stale_fits_cannot_be_resumed(tmp_path, prior):
    from baselines.run import completed

    path = tmp_path / "large.jsonl"
    lb._append(path, prior)
    original = path.read_bytes()
    source = {"revision": "new"}
    with pytest.raises(ValueError, match="benchmark source"):
        lb._checkpoints(path, 4, 1000, 10000, "large", 5, source)
    with pytest.raises(ValueError, match="benchmark source"):
        completed([prior], None, {}, source)
    assert path.read_bytes() == original
