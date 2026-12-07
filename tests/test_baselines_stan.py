"""The hand-written Stan programs in bench/baselines/stan/ are the same models as the PyMC
originals (issue #89): Stan's and PyMC's log densities, Jacobian included, differ by the same
constant at 10 random points. Skipped where CmdStan is not installed (the default pixi
environment); run with ``pixi run -e baselines pytest tests/test_baselines_stan.py -q``."""
import pathlib
import shutil
import sys

import pytest

cmdstanpy = pytest.importorskip("cmdstanpy")
try:
    cmdstanpy.cmdstan_path()
except ValueError:
    pytest.skip("CmdStan is not installed", allow_module_level=True)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "baselines"))
import check_stan  # noqa: E402
import models  # noqa: E402


@pytest.mark.parametrize("name", models.SMALL)
def test_stan_matches_pymc(name):
    r = check_stan.check(name, points=10, seed=0, rtol=1e-8, verbose=False)
    assert r["ok"], r


def test_check_catches_a_different_prior(tmp_path, monkeypatch):
    """The check is not vacuous: a Stan program with one prior changed (tau's scale 5 -> 4)
    gives a log-density difference that varies between points."""
    src = models.STAN_DIR / "eight_schools.stan"
    bad = tmp_path / "eight_schools.stan"
    text = src.read_text()
    assert "tau ~ cauchy(0, 5);" in text
    bad.write_text(text.replace("tau ~ cauchy(0, 5);", "tau ~ cauchy(0, 4);"))
    monkeypatch.setattr(models, "STAN_DIR", tmp_path)
    monkeypatch.setattr(check_stan, "CACHE", tmp_path / "build")
    r = check_stan.check("eight_schools", points=10, seed=0, rtol=1e-8, verbose=False)
    assert not r["ok"] and r["max_rel"] > 1e-6, r
    shutil.rmtree(tmp_path / "build", ignore_errors=True)
