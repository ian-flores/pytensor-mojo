"""Non-Stan workers should never build a second dataset for CmdStan."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from baselines import models, run


@pytest.mark.parametrize("name", models.MODELS)
def test_build_without_stan_inputs(name, monkeypatch):
    size = models.REDUCED.get(name, {})
    original = models.build(name, **size)
    assert original.stan_data

    def unexpected(*args, **kwargs):
        pytest.fail("generated Stan inputs in a PyMC-only worker")

    for helper in ("_poisson_data", "_hier_stan_data", "_robust_data", "_beta_binomial_data", "_mmm_stan_data"):
        monkeypatch.setattr(models, helper, unexpected)
    lean = models.build(name, include_stan_data=False, **size)
    assert lean.stan_data is None and lean.size == size and lean.stan_file == original.stan_file
    assert list(lean.model.named_vars) == list(original.model.named_vars)
    for a, b in zip(lean.model.observed_RVs, original.model.observed_RVs, strict=True):
        np.testing.assert_array_equal(lean.model.rvs_to_values[a].eval(), original.model.rvs_to_values[b].eval())


@pytest.mark.parametrize("sampler", run.SAMPLERS)
def test_worker_requests_stan_data_only_for_stan(monkeypatch, sampler):
    class Built(Exception):
        pass

    def build(name, *, include_stan_data, **size):
        assert name == "poisson_glm_large"
        assert include_stan_data is (sampler == "stan")
        assert size == {"N": 10}
        raise Built

    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "models", models)
    monkeypatch.setattr(models, "build", build)
    monkeypatch.setenv("XLA_FLAGS", "")
    args = SimpleNamespace(model="poisson_glm_large", sampler=sampler, size='{"N": 10}', chains=4)
    with pytest.raises(Built):
        run.worker(args)


@pytest.mark.parametrize("change", [{}, {"match": False}, {"n_finite": 19}, {"n_nonfinite_grad": 1}])
def test_mojo_check_requires_all_finite_points(monkeypatch, change):
    from baselines import check_mojo

    def build(name, *, include_stan_data):
        assert name == "poisson_glm_large" and not include_stan_data
        return SimpleNamespace(model=object())

    def compare(*args, **kwargs):
        assert kwargs == {"n_points": 20, "seed": 42, "rtol": 1e-10}
        return {"match": True, "n_finite": 20, "n_nonfinite_grad": 0, **change}

    monkeypatch.setattr(models, "build", build)
    monkeypatch.setattr(check_mojo, "compile_model_capi", lambda *a: (None, None, 11, None))
    monkeypatch.setattr(check_mojo, "check_vs_pymc", compare)
    assert check_mojo.check("poisson_glm_large")["ok"] == (not change)


def test_mojo_check_cli_records_both_results(monkeypatch, tmp_path):
    import json

    from baselines import check_mojo

    out = tmp_path / "checks.jsonl"
    names = ["poisson_glm_large", "geo_mmm_large"]
    monkeypatch.setattr(sys, "argv", ["check_mojo.py", "--models", ",".join(names), "--out", str(out)])
    monkeypatch.setattr(check_mojo, "check", lambda name: {"model": name, "ok": name == names[1]})
    with pytest.raises(SystemExit, match=names[0]):
        check_mojo.main()
    assert [json.loads(line) for line in out.read_text().splitlines()] == [check_mojo.check(n) for n in names]
    with pytest.raises(FileExistsError):
        check_mojo.main()
