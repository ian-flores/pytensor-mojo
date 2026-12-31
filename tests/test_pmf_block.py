"""Independent conditional reference, chain schedule and PMF study guardrails."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/gallery"))

import pmf_block as block
import pmf_study


def ratings():
    # Includes a user with no ratings and an item with no ratings.
    return np.array([[2, 3, np.nan, 1], [np.nan] * 4, [4, np.nan, np.nan, 5.]])


@pytest.mark.parametrize("rho", [0., -0.8, 0.4])
def test_correlated_conditional_matches_dense_solve(rho):
    update = block._kernel()
    rng = np.random.default_rng(91)
    for data, prior in [(ratings(), 1.4), (ratings().T, 2.7)]:
        n, m = data.shape
        sampler = block._Block(data, prior, 2., update)
        for _ in range(20):
            old = rng.standard_normal((n, 10))
            other = rng.standard_normal((m, 10))
            noise = rng.standard_normal((n, 10))
            actual = old.copy()
            sampler.step(actual, other, noise, rho)
            for i, row in enumerate(data):
                valid = np.isfinite(row)
                z = other[valid]
                precision = prior * np.eye(10) + 2 * z.T @ z
                mean = np.linalg.solve(precision, 2 * z.T @ row[valid])
                jitter = np.linalg.solve(np.linalg.cholesky(precision).T, noise[i])
                expected = mean + rho * (old[i] - mean) + np.sqrt(1 - rho**2) * jitter
                np.testing.assert_allclose(actual[i], expected, rtol=1e-10, atol=1e-12)


def test_symmetry_update_preserves_likelihood_and_priors():
    rng = np.random.default_rng(23)
    u, v = rng.normal(size=(2, 5, 10))
    q = block._orientation(rng)
    np.testing.assert_allclose(q.T @ q, np.eye(10), atol=1e-12)
    np.testing.assert_allclose((u @ q) @ (v @ q).T, u @ v.T, atol=1e-12)
    for a in (u, v):
        np.testing.assert_allclose(np.linalg.norm(a @ q, axis=1), np.linalg.norm(a, axis=1))


def test_chain_schedule_and_reproducibility(monkeypatch):
    calls = []
    step = block._Block.step

    def count(self, *args):
        calls.append(self.shape)
        step(self, *args)

    monkeypatch.setattr(block._Block, "step", count)
    opts = {"draws": 5, "tune": 3, "sweeps": 2, "seed": 91, "chains": 4, "rho": -0.8}
    a = block.sample(ratings(), 1., 2., 3., **opts)
    for shape in ((3, 4), (4, 3)):
        assert calls.count(shape) == 4 * (3 + 5 * 2)
    b = block.sample(ratings(), 1., 2., 3., **opts)
    for n, x, y in zip((3, 4), a, b, strict=True):
        assert x.shape == (4, 5, n, 10)
        np.testing.assert_array_equal(x, y)
        assert not np.array_equal(x[0], x[1])


@pytest.mark.parametrize("flags", [
    ["nuts", "--rho", "0"], ["nuts", "--sweeps", "1"], ["nuts", "--draws", "3"],
    ["blocked"], ["blocked", "--sweeps", "0", "--rho", "0"],
    ["blocked", "--sweeps", "1", "--rho", "1"], ["blocked", "--sweeps", "1", "--rho", "-1"],
])
def test_invalid_study(tmp_path, flags):
    with pytest.raises(SystemExit):
        pmf_study.parse_args(["--out", str(tmp_path / "out.json"), "--sampler", *flags])


def test_gradient_check_rejects_wrong_precision():
    import pymc as pm
    from pymc.model.transform.optimization import freeze_dims_and_data

    train = ratings()
    i, j = np.where(~np.isnan(train))
    with pm.Model() as model:
        v = pm.Normal("V", shape=(4, 10))
        u = pm.Normal("U", shape=(3, 10))
        pm.Normal("R", (u[i] * v[j]).sum(axis=-1), sigma=1., observed=train[i, j])
    model = freeze_dims_and_data(model)
    result = block.check_conditionals(model, train, 1., 1., 1.)
    assert result["max_abs_center_gradient"] < 1e-10
    assert result["max_rel_whitening_error"] < 1e-10
    with pytest.raises(AssertionError):
        block.check_conditionals(model, train, 1., 2., 1.)


def test_study_split_digest_tracks_locations_and_values():
    data = ratings()
    signature = pmf_study.split_digest(data)
    assert signature == pmf_study.split_digest(np.asfortranarray(data))
    assert signature != pmf_study.split_digest(data[::-1])
    data[0, 0] += 1
    assert signature != pmf_study.split_digest(data)


@pytest.mark.parametrize("sampler", ["nuts", "blocked"])
def test_study_preserves_draw_counts_and_distinguishes_sampler_stats(tmp_path, monkeypatch, sampler):
    from types import SimpleNamespace

    import pytensor_mojo.sample as sampling

    opts = ["--out", str(tmp_path / "result.json"), "--sampler", sampler, "--draws", "20", "--tune", "7"]
    if sampler == "blocked":
        opts += ["--rho", "-0.8", "--sweeps", "3"]
    args = pmf_study.parse_args(opts)
    model = object()
    example = SimpleNamespace(model=model, alpha_u=14., alpha_v=13., alpha=2.)
    test = ratings()
    monkeypatch.setattr(pmf_study.pmf, "notebook", lambda root: None)
    monkeypatch.setattr(pmf_study, "setup", lambda path: (example, ratings(), test))
    monkeypatch.setattr(pmf_study.pmf, "checked_model", lambda m: (model, {"symbol": "test"}))
    u, v = (np.broadcast_to(1., (4, 20, n, 10)) for n in (943, 1682))
    monkeypatch.setattr(pmf_study.pmf_mixing, "held_out", lambda a, b, c: {"correct": a is u and b is v and c is test})

    def check_nuts(m, **kwargs):
        assert sampler == "nuts" and m is model
        assert kwargs["draws"] == 20 and kwargs["tune"] == 7
        return SimpleNamespace(posterior={"U": SimpleNamespace(values=u), "V": SimpleNamespace(values=v)},
                               sample_stats={"diverging": np.array([1]), "reached_max_treedepth": np.array([2])})

    def check_block(train, **kwargs):
        assert sampler == "blocked" and kwargs["sweeps"] == 3 and kwargs["rho"] == -0.8
        assert kwargs["draws"] == 20 and kwargs["tune"] == 7
        return u, v

    monkeypatch.setattr(sampling, "sample", check_nuts)
    monkeypatch.setattr(block, "sample", check_block)
    monkeypatch.setattr(block, "check_conditionals", lambda *a, **kw: {"points_per_block": 20})
    result = pmf_study.run(args)
    assert result["mixing"]["correct"]
    assert result["draws"] == 20 and result["tune"] == 7 and result["sampler"] == sampler
    if sampler == "blocked":
        assert "divergences" not in result and "max_depth_hits" not in result
        assert result["conditional_check"]["points_per_block"] == 20
    else:
        assert result["divergences"] == 1 and result["max_depth_hits"] == 2


def test_published_study_uses_matched_controls_and_an_independent_repeat():
    import json

    directory = Path(pmf_study.__file__).parent
    original = json.loads((directory / "pmf_mixing_linux_x86_64.json").read_text())
    study = json.loads((directory / "pmf_study_linux_x86_64.json").read_text())
    assert study["examples_revision"] == original["examples_revision"]
    assert study["kernel_check"]["n_finite"] == 20 and study["kernel_check"]["match"]
    assert study["conditional_check"]["points_per_block"] == 20
    for name in ("held_out_means", "draw_rmse"):
        assert study["nuts_first_500"][name] == original["mixing"][name]
    nuts, plain, relaxed, spaced, repeat = study["runs"]
    assert nuts["sampler"] == "nuts"
    assert [(r["rho"], r["sweeps"], r["seed"]) for r in (plain, relaxed, spaced, repeat)] == [
        (0., 1, 100), (-0.8, 1, 100), (-0.8, 16, 100), (-0.8, 16, 101)]
    for run in study["runs"]:
        assert (run["chains"], run["tune"], run["draws"]) == (4, 500, 2000)
        stats = run["mixing"]["held_out_means"]
        assert stats["count"] == 10_000 and len(stats["chain_mean_rmse"]) == 4
        assert (stats["rhat_ge_1_01"] == 0) == (stats["max_rhat"] < 1.01)
        assert (stats["bulk_ess_lt_400"] == 0) == (stats["min_bulk_ess"] >= 400)
    for run in (nuts, spaced):
        assert run["mixing"]["raw_coordinates"]["count"] == 26_250
        assert run["mixing"]["aligned_coordinates"]["count"] == 26_250
        assert run["mixing"]["factor_row_norms"]["count"] == 2_625
