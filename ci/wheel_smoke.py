"""Check an installed pytensor-mojo wheel the way a new user would use it.

Run from a directory outside the repository, with the Python of a clean environment that
has only the wheel and its dependencies:

    python -P ci/wheel_smoke.py

It fails unless the package, the Mojo compiler and mojo-nuts all come from that environment,
and a small Poisson regression samples to the known posterior means.
"""
import pathlib
import sys

import numpy as np
import pymc as pm

import pytensor_mojo
from pytensor_mojo import _paths
from pytensor_mojo.sample import sample

# Posterior means of the model below with random_seed=1, from macOS arm64 (6 Dec 2026).
# Linux x86-64 and arm64 agree to 1e-12.
EXPECTED = {"a": 0.2391575728, "b": 0.5561925763}


def main() -> None:
    prefix = pathlib.Path(sys.prefix).resolve()
    assert not _paths.in_checkout(), f"imported from a checkout: {pytensor_mojo.__file__}"
    for what, path in (("package", pytensor_mojo.__file__), ("mojo", _paths.find_mojo()),
                       ("mojo-nuts", _paths.find_sampler())):
        # not resolved: a venv's bin/ entries may be links into a shared cache
        assert pathlib.Path(path).absolute().is_relative_to(prefix), f"{what} is outside {prefix}: {path}"
        print(f"{what}: {path}")

    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = rng.poisson(np.exp(0.3 + 0.5 * x))
    with pm.Model() as model:
        a = pm.Normal("a", 0, 1)
        b = pm.Normal("b", 0, 1)
        pm.Poisson("y", mu=pm.math.exp(a + b * x), observed=y)
    idata = sample(model, chains=4, tune=1000, draws=1000, random_seed=1)

    for name, want in EXPECTED.items():
        got = float(idata["posterior"][name].mean())
        print(f"{name}: {got:.10f} (expected {want:.10f})")
        assert abs(got - want) < 1e-6, f"{name}: {got} differs from {want}"
    print(f"ok: Python {sys.version.split()[0]} on {sys.platform}")


if __name__ == "__main__":
    main()
