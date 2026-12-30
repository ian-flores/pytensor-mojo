"""PMF smoke-test guardrails with no sampling or network in CI."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "gallery"))

import pmf


def test_pmf_checks_all_inputs(tmp_path, monkeypatch):
    for name in pmf.FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(pmf.subprocess, "check_output", lambda *a, **kw: pmf.notebooks.PINNED_SHA + "\n")
    monkeypatch.setattr(pmf.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert pmf.notebook(tmp_path) == tmp_path / pmf.PATH
    monkeypatch.setattr(pmf.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    with pytest.raises(ValueError, match="pinned"):
        pmf.notebook(tmp_path)
    monkeypatch.setattr(pmf.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    (tmp_path / pmf.FILES[-1]).unlink()
    with pytest.raises(ValueError, match="pinned"):
        pmf.notebook(tmp_path)


@pytest.mark.parametrize("change", [{"match": False}, {"n_finite": 19}, {"n_nonfinite_grad": 1}])
def test_pmf_never_samples_a_failed_kernel(monkeypatch, change):
    def compile_model(model, call):
        return {"tier": "A", "dim": 26250, "_frozen": model,
                "logp_check": {"match": True, "n_finite": 20, "n_nonfinite_grad": 0, **change}}

    monkeypatch.setattr(pmf.intercept, "classify_and_compile", compile_model)
    with pytest.raises(ValueError, match="full-size"):
        pmf.checked_model(object())
    change.clear()
    model = object()
    frozen, info = pmf.checked_model(model)
    assert frozen is model and "_frozen" not in info


def test_pmf_all_factors_and_partial_chunk(monkeypatch):
    import arviz_stats as azs

    sizes = []

    def rhat(a):
        sizes.append(a.shape[2])
        return np.array([1.2 if a.shape[2] == 18 else 1.0])

    monkeypatch.setattr(azs, "rhat", rhat)
    monkeypatch.setattr(azs, "ess", lambda a, method: np.array([a.shape[2]]))
    posterior = {key: SimpleNamespace(values=np.broadcast_to(1., (4, 500, n, 10)))
                 for key, n in (("U", 943), ("V", 1682))}
    trace = SimpleNamespace(posterior=posterior, sample_stats={"diverging": np.array([1, 1, 0])})
    assert pmf.diagnostics(trace) == {"min_bulk_ess": 15, "max_rhat": 1.2, "divergences": 2}
    assert sum(sizes) == 2625
    posterior["U"].values = np.zeros((1, 1, 1, 1))
    with pytest.raises(ValueError, match="shape"):
        pmf.diagnostics(trace)


def test_pmf_notebook_can_stack_posterior_draws():
    import xarray as xr

    u = np.arange(24).reshape(2, 3, 4)
    post = xr.Dataset({"U": (("chain", "draw", "user"), u)})
    for posterior in (post, xr.DataTree(post)):
        idata = pmf.notebook_trace(SimpleNamespace(posterior=posterior))
        samples = idata.posterior.stack(sample=("chain", "draw"))
        np.testing.assert_array_equal(samples["U"].isel(sample=4), u[1, 1])
