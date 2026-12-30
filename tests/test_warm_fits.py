"""Regression checks for the paired measurement protocol in bench/warm_fits.py."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import warm_fits  # noqa: E402


def test_recorded_warm_pairs():
    rows = [json.loads(line) for line in (ROOT / "bench/warm_fits_linux.jsonl").read_text().splitlines()]
    assert len(rows) == 10
    for name, target in (("eight_schools", 0.95), ("gp_marginal", 0.8)):
        model_rows = [r for r in rows if r["model"] == name]
        assert [r["seed"] for r in model_rows] == list(range(100, 105))
        for i, row in enumerate(model_rows):
            assert row["order"] == (["nutpie", "mojo"] if i % 2 else ["mojo", "nutpie"])
            assert row["target_accept"] == target
            assert row["pymc"]["match"] and row["pymc"]["n_finite"] == 20
            assert 0 < row["mojo"]["driver_sample_s"] < row["mojo"]["wall_s"]
            assert row["mojo"]["params"].keys() == row["nutpie"]["params"].keys()
            assert not warm_fits.runners.posterior_disagreements(row["mojo"]["params"], row["nutpie"]["params"])
            for backend in row["order"]:
                result = row[backend]
                assert result["min_ess"] == min(x["ess_bulk"] for x in result["params"].values())
                assert result["max_rhat"] == max(x["rhat"] for x in result["params"].values())


@pytest.mark.parametrize("change", [{"match": False}, {"n_finite": 19}, {"n_nonfinite_grad": 1}])
def test_failed_kernel_stops_before_sampling(monkeypatch, change):
    import pytensor_mojo.ndlinker as linker
    from bench.posteriordb import sweep

    monkeypatch.setattr(linker, "compile_model_capi", lambda *a: (None, None, 1, None))
    monkeypatch.setattr(sweep, "check_vs_pymc", lambda *a: {"match": True, "n_finite": 20,
                                                         "n_nonfinite_grad": 0, **change})
    with pytest.raises(ValueError, match="gp_marginal"):
        next(warm_fits.pairs("gp_marginal", None, [100], 0.8))


def test_paired_trace_measurements():
    data = ROOT / "bench/trace_overhead_linux.jsonl"
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    assert [r["seed"] for r in rows] == list(range(100, 120))
    for i, row in enumerate(rows):
        assert row["order"] == (["packed", "inline"] if i % 2 else ["inline", "packed"])
        assert row["divergences"] == 0
        for name in row["order"]:
            timing = row[name]
            assert min(timing.values()) > 0
            assert timing["wall_s"] == pytest.approx(
                timing["driver_s"] + timing["transfer_s"] + timing["conversion_s"]
            )
