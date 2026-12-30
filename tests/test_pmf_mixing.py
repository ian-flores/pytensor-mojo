"""Synthetic PMF chains with known rotations and genuinely shifted predictions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench/gallery"))

import pmf_mixing


def factors():
    rng = np.random.default_rng(678)
    u = rng.normal(size=(4, 200, 3, 2)) * 0.1 + [[2, 1], [3, 1], [1, -1]]
    v = rng.normal(size=(4, 200, 2, 2)) * 0.1 + [[1, 1], [1, 0]]
    test = np.array([[3, np.nan], [4, 3], [np.nan, np.nan]])
    return u, v, test


def test_shared_rotation_preserves_predictions_and_reference():
    u, v, test = factors()
    # Rotate and reflect the chains together, preserving the first reference.
    q = np.array([np.eye(2), [[0, 1], [-1, 0]], [[1, 0], [0, -1]], -np.eye(2)])[:, None]
    a, b = u @ q, v @ q
    align = pmf_mixing._rotations(a, b)
    ref = pmf_mixing._rotations(u, v)
    np.testing.assert_allclose(a @ align, u @ ref, atol=1e-12)
    np.testing.assert_allclose(b @ align, v @ ref, atol=1e-12)
    report = pmf_mixing.mixing(a, b, test, block=2)
    expected = pmf_mixing.mixing(u, v, test)
    for key, values in expected.items():
        for metric, value in values.items():
            assert report[key][metric] == pytest.approx(value)
    assert report["factor_row_norms"]["count"] == 5
    assert report["aligned_coordinates"]["count"] == 10
    held = report["held_out_means"]
    assert held["count"] == 3
    assert report["draw_rmse"]["count"] == 1
    valid = ~np.isnan(test)
    means = (u @ v.swapaxes(-1, -2)).mean(axis=1)[:, valid]
    np.testing.assert_allclose(held["chain_mean_rmse"], np.sqrt(np.mean((means - test[valid]) ** 2, axis=1)))
    assert held["max_chain_mean_range"] == pytest.approx(np.ptp(means, axis=0).max())


def test_shifted_chain_fails_even_after_alignment():
    u, v, test = factors()
    u[-1, :, 1, 0] += 2.0
    report = pmf_mixing.mixing(u, v, test, block=2)
    assert report["held_out_means"]["max_rhat"] > 1.1
    assert report["held_out_means"]["rhat_ge_1_01"] >= 2
    assert report["held_out_means"]["min_bulk_ess"] < 50
    assert report["draw_rmse"]["max_rhat"] > 1.1


def test_mixing_rejects_malformed_inputs():
    u, v, test = factors()
    with pytest.raises(ValueError, match="shapes"):
        pmf_mixing.mixing(u, v[:, :-1], test)
    with pytest.raises(ValueError, match="held-out"):
        pmf_mixing.mixing(u, v, np.full_like(test, np.nan))
    u[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        pmf_mixing.mixing(u, v, test)


def test_published_diagnostics_cover_every_coordinate_and_rating():
    import json

    path = Path(pmf_mixing.__file__).with_name("pmf_mixing_linux_x86_64.json")
    record = json.loads(path.read_text())
    checks = record["mixing"]
    assert checks["raw_coordinates"]["count"] == checks["aligned_coordinates"]["count"] == 26_250
    assert checks["raw_coordinates"]["max_rhat"] == record["max_rhat"]
    assert checks["raw_coordinates"]["min_bulk_ess"] == record["min_bulk_ess"]
    assert checks["factor_row_norms"]["count"] == 943 + 1682
    assert checks["held_out_means"]["count"] == 10_000
    assert len(checks["held_out_means"]["chain_mean_rmse"]) == record["chains"] == 4
    assert checks["draw_rmse"]["count"] == 1
    for summary in checks.values():
        assert 0 <= summary["rhat_ge_1_01"] <= summary["count"]
        assert 0 <= summary["bulk_ess_lt_400"] <= summary["count"]
        assert summary["median_rhat"] <= summary["p95_rhat"] <= summary["max_rhat"]
        assert 0 < summary["min_bulk_ess"] <= summary["median_bulk_ess"]
