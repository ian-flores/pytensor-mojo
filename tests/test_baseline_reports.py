"""Use synthetic completed experiments for the paired reports. No sampling in CI."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
from baselines import models, run  # noqa: E402


def experiment(protocol="five"):
    small = protocol == "five"
    for model in models.SMALL if small else models.SMALL + models.LARGE:
        for sampler in ("mojo", "nutpie", "pymc") if small else run.SAMPLERS:
            for seed in range(1, 6):
                yield {
                    "source": {"revision": "test"}, "model": model, "sampler": sampler, "seed": seed, "size": None,
                    "chains": 4, "tune": 1000, "draws": 1000 if small else 10_000,
                    "blas_threads": "1", "blas_env": dict.fromkeys(run.BLAS_VARS, "1"),
                    "machine": {"cpu": "test", "os": "Linux", "cores_logical": 4, "python": "3.12",
                                "load_1min": seed},
                    "versions": {"numpy": "2.5.5", "pymc": "6.4.0", "pytensor": "3.3.8"},
                    "compile_s": 1, "sampling_s": 2, "total_s": 4, "min_ess_bulk": 1000,
                    "min_ess_tail": 500, "ess_bulk_per_s": 500, "max_rhat": 1.001,
                    "divergences": 0, "leftover_processes": 0, "dim": 1,
                    "params": {"mu": {"mean": seed, "sd": 1, "mcse": 0.03}},
                }


@pytest.mark.parametrize("protocol,count,pairs", [("five", 75, 10), ("eight", 240, 40)])
def test_protocol_table_matches_seeds_in_any_order(protocol, count, pairs):
    fits = list(experiment(protocol))
    fits[-1]["leftover_processes"] = 1
    for r in fits:
        if r["sampler"] == "mojo":
            r["versions"]["mojo"] = "1.2.0"
    fits[0], fits[2] = fits[2], fits[0]
    text = run.protocol_table(fits[::-1], protocol)
    assert text.count("| yes |") == pairs
    assert f"1 of {count}" in text
    assert "1.00 to 5.00" in text
    fits[-1]["params"]["mu"]["mean"] += 2
    text = run.protocol_table(fits, protocol)
    assert "**NO** (1 of 5 runs)" in text and "seed 5:" in text


@pytest.mark.parametrize("change,match", [
    ({"model": "other"}, "unexpected"),
    ({"source": {"revision": "other"}}, "benchmark source"),
    ({"sampler": "numpyro"}, "unexpected"),
    ({"seed": 4}, "duplicate"),
    ({"seed": 99}, "unpaired"),
    ({"size": {"N": 10}}, "model size"),
    ({"draws": 10_000}, "draws"),
    ({"blas_threads": "default"}, "BLAS"),
    ({"blas_env": {}}, "BLAS"),
    ({"versions": {"pymc": "6.5.1"}}, "versions"),
    ({"params": {}}, "parameters"),
    ({"sampling_s": float("nan")}, "sampling_s"),
    ({"max_rhat": float("inf")}, "max_rhat"),
    ({"ess_bulk_per_s": 1000}, "ESS/s"),
    ({"divergences": None}, "divergences"),
    ({"leftover_processes": -1}, "leftover_processes"),
])
def test_protocol_table_rejects_mixed_or_invalid_records(change, match):
    fits = list(experiment())
    fits[-1].update(change)
    with pytest.raises(ValueError, match=match):
        run.protocol_table(fits, "five")


def test_incomplete_and_mixed_experiments():
    fits = list(experiment())
    with pytest.raises(ValueError, match="5 distinct"):
        run.protocol_table(fits[:-1], "five")
    fits[-1]["machine"]["cpu"] = "other"
    with pytest.raises(ValueError, match="mixed hosts"):
        run.protocol_table(fits, "five")
    fits[-1]["machine"]["cpu"] = "test"
    fits[-1]["params"]["mu"]["mcse"] = float("nan")
    with pytest.raises(ValueError, match="invalid summary"):
        run.protocol_table(fits, "five")


@pytest.mark.parametrize("change", [{"seed": 42}, {"blas_threads": "default"}])
def test_partial_table_never_substitutes_another_reference(change):
    fits = list(experiment())[:10]
    fits[5].update(change)
    assert "missing paired reference" in run.table(fits)
    assert "missing paired reference" in run.table(fits[::-1])


@pytest.mark.parametrize("setting", [None, "unknown", "typo"])
def test_unknown_blas_settings_do_not_form_a_pair(setting):
    fits = list(experiment())[:10]
    for fit in fits:
        if setting is None:
            del fit["blas_threads"]
        else:
            fit["blas_threads"] = setting
    text = run.table(fits)
    assert "missing paired reference" in text
    assert "| yes |" not in text


def test_protocol_checks_observed_blas_threads_when_available():
    fits = list(experiment())
    # Accelerate may only be visible in NumPy's build configuration.
    fits[0]["blas"] = [{"numpy_blas": "blas"}]
    fits[1]["blas"] = None
    fits[2]["blas"] = [{"user_api": "openmp", "num_threads": 8},
                       {"user_api": "blas", "num_threads": 1}]
    assert run.protocol_table(fits, "five").count("| yes |") == 10
    fits[2]["blas"].append({"user_api": "blas", "num_threads": 4})
    with pytest.raises(ValueError, match="BLAS.*4"):
        run.protocol_table(fits, "five")
