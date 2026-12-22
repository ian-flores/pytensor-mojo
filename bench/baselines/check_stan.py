"""Check that each hand-written Stan program is the same model as its PyMC original.

For random points in PyMC's unconstrained space, map the point to constrained values, then
evaluate PyMC's ``model.logp(jacobian=True)`` and Stan's log density with the Jacobian
(CmdStan's ``log_prob`` method) at the same constrained values. Stan drops normalizing
constants (``~`` statements), PyMC keeps them, so the two differ by a constant; the check is
that the difference is the same at every point, to a relative tolerance of ``rtol`` of the
log density's magnitude.

USAGE
  python bench/baselines/check_stan.py [--models a,b] [--points 10] [--reduced] [--rtol 1e-8]

``--reduced`` checks the three large models at smaller data sizes (models.REDUCED).
Compiled Stan programs are kept in .cache/stan/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import models as M  # noqa: E402
import stan_utils  # noqa: E402

CACHE = M.ROOT / ".cache" / "stan"


def compile_stan(stan_file, out_dir=None):
    """Compile a baseline into its requested directory or the default cache."""
    return stan_utils.compile_stan(stan_file, out_dir or CACHE)


def check(name, points=10, seed=0, rtol=1e-8, reduced=False, verbose=True):
    """Return the range of log densities and the largest discrepancy."""
    size = M.REDUCED.get(name, {}) if reduced else {}
    b = M.build(name, **size)
    t = time.perf_counter()
    sm = compile_stan(b.stan_file)
    compile_s = time.perf_counter() - t
    res = stan_utils.compare_logp(b.model, sm, b.stan_data, points=points, seed=seed, rtol=rtol)
    res.update(model=name, size=b.size or "full", compile_s=compile_s)
    if verbose:
        print(f"{name} ({res['size']}): logp from {res['lp_range'][0]:.6g} to {res['lp_range'][1]:.6g}, "
              f"PyMC - Stan = {res['constant']:.10g} (constant), largest deviation {res['max_abs']:.3g} "
              f"absolute, {res['max_rel']:.3g} relative -> {'OK' if res['ok'] else 'FAIL'}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(M.MODELS))
    ap.add_argument("--points", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rtol", type=float, default=1e-8)
    ap.add_argument("--reduced", action="store_true", help="large models at reduced data sizes")
    ap.add_argument("--json", default=None, help="also write the results to this file")
    a = ap.parse_args()
    res = [check(m, a.points, a.seed, a.rtol, a.reduced) for m in a.models.split(",")]
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, indent=1))
    bad = [r["model"] for r in res if not r["ok"]]
    print("all Stan programs match PyMC" if not bad else f"MISMATCH: {', '.join(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
