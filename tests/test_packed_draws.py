"""The packed driver path must preserve the public trace and raw formats."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytensor_mojo.sample as sampling


def metadata():
    return {"dim": 2, "chains": [{"n_draws": 3, "draws": []} for _ in range(2)]}


def test_packed_chain_order_and_legacy_fallback(tmp_path):
    path = tmp_path / "draws.f64"
    values = np.arange(12, dtype="<f8").reshape(2, 3, 2)
    raw = metadata()
    values.tofile(path)
    sampling._read_draws(raw, path, 2, 3, 2)
    path.unlink()
    np.testing.assert_array_equal(raw["_packed_draws"], values)
    raw = metadata()
    for chain, expected in zip(raw["chains"], values, strict=True):
        chain["draws"] = expected.ravel().tolist()
    sampling._read_draws(raw, path, 2, 3, 2)
    assert "_packed_draws" not in raw


@pytest.mark.parametrize("size", [0, 95, 97, 104])
def test_rejects_wrong_length(tmp_path, size):
    path = tmp_path / "draws.f64"
    path.write_bytes(bytes(size))
    with pytest.raises(ValueError, match="length"):
        sampling._read_draws(metadata(), path, 2, 3, 2)


def test_rejects_inconsistent_responses(tmp_path):
    raw = metadata()
    path = tmp_path / "draws.f64"
    raw["chains"][0]["draws"] = [1.] * 6
    with pytest.raises(ValueError, match="missing"):
        sampling._read_draws(raw, path, 2, 3, 2)
    path.write_bytes(bytes(96))
    with pytest.raises(ValueError, match="ambiguous"):
        sampling._read_draws(raw, path, 2, 3, 2)
    for shape in [(1, 3, 2), (2, 3, 1), (2, 2, 2)]:
        with pytest.raises(ValueError, match="shape"):
            sampling._read_draws(raw, path, *shape)


def test_sampler_binary_and_json_agree(monkeypatch):
    import pymc as pm

    try:
        sampling.find_sampler()
    except FileNotFoundError:
        pytest.skip("build sampler: pixi run build-sampler")
    with pm.Model() as model:
        x = pm.Normal("x", shape=2)
        scale = pm.HalfNormal("scale")
        pm.Deterministic("scaled", x * scale)
    options = {"chains": 2, "cores": 1, "tune": 100, "draws": 64, "random_seed": 17,
                   "compute_convergence_checks": False, "progressbar": False}
    reference = sampling.sample(model, **options)
    read = sampling._read_draws
    packed = []

    def checked(raw, path, *shape):
        read(raw, path, *shape)
        packed.append(raw["_packed_draws"].shape)

    monkeypatch.setattr(sampling, "_read_draws", checked)
    monkeypatch.setattr(sampling, "_BINARY_DRAW_VALUES", 0)
    result = sampling.sample(model, **options)
    raw = sampling.sample(model, return_raw=True, **options)
    assert packed == [(2, 64, 3)]
    assert isinstance(raw["chains"][0]["draws"], list)
    assert len(raw["chains"][0]["draws"]) == 64 * 3
    for group in ("posterior", "sample_stats"):
        assert reference[group].to_dataset().equals(result[group].to_dataset())


def test_driver_protects_draws_destination(tmp_path):
    import subprocess

    try:
        driver = sampling.find_sampler()
    except FileNotFoundError:
        pytest.skip("build sampler: pixi run build-sampler")
    existing = tmp_path / "already-here"
    existing.write_bytes(b"keep me")
    new = tmp_path / "new-file"
    for path in (existing, new):
        result = subprocess.run([driver, "--draws-out", path, "--out", new], check=False, capture_output=True, text=True)
        assert result.returncode != 0 and "--draws-out" in result.stderr
    assert existing.read_bytes() == b"keep me" and not new.exists()
