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
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import models as M  # noqa: E402

CACHE = M.ROOT / ".cache" / "stan"


def compile_stan(stan_file, out_dir=None):
    """CmdStanModel for ``stan_file``, built in ``out_dir`` (default .cache/stan; the
    executable is reused while the source is unchanged)."""
    from cmdstanpy import CmdStanModel
    out_dir = pathlib.Path(out_dir or CACHE)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / stan_file.name
    if not dst.exists() or dst.read_text() != stan_file.read_text():
        shutil.copyfile(stan_file, dst)
    return CmdStanModel(stan_file=str(dst))


def random_points(model, n, seed=0, scale=0.5):
    """``n`` points: PyMC's initial point plus N(0, scale) noise in the unconstrained space.
    Returns (list of value-var dicts, list of constrained free-RV dicts)."""
    rng = np.random.default_rng(seed)
    ip = model.initial_point()
    # free RVs written as functions of the value variables (the backward transforms)
    outs = model.replace_rvs_by_values(model.free_RVs)
    to_constrained = model.compile_fn(outs, inputs=model.value_vars, on_unused_input="ignore", point_fn=False)
    unc, con = [], []
    for _ in range(n):
        u = {k: np.asarray(v + rng.normal(scale=scale, size=np.shape(v)), dtype=np.float64) for k, v in ip.items()}
        vals = to_constrained(*[u[v.name] for v in model.value_vars])
        unc.append(u)
        con.append({rv.name: np.asarray(x) for rv, x in zip(model.free_RVs, vals)})
    return unc, con


def check(name, points=10, seed=0, rtol=1e-8, reduced=False, verbose=True):
    """Returns a dict with the per-point log densities and the largest discrepancy."""
    from cmdstanpy import write_stan_json
    size = M.REDUCED.get(name, {}) if reduced else {}
    b = M.build(name, **size)
    t = time.perf_counter()
    sm = compile_stan(b.stan_file)
    compile_s = time.perf_counter() - t
    logp = b.model.compile_logp(jacobian=True)
    unc, con = random_points(b.model, points, seed)
    lp_pymc = np.array([float(logp(u)) for u in unc])
    lp_stan = []
    with tempfile.TemporaryDirectory() as d:
        data = pathlib.Path(d) / "data.json"
        write_stan_json(str(data), b.stan_data)
        for c in con:
            r = sm.log_prob(params={k: v.tolist() for k, v in c.items()}, data=str(data), jacobian=True,
                            sig_figs=18)
            lp_stan.append(float(r["lp__"].iloc[0]))
    lp_stan = np.array(lp_stan)
    diff = lp_pymc - lp_stan
    # discrepancy of each point's difference from the first point's, relative to |log density|
    scale = np.maximum(np.abs(lp_pymc), 1.0)
    rel = np.abs(diff - diff[0]) / scale
    res = dict(model=name, size=b.size or "full", points=points, constant=float(diff[0]),
               max_abs=float(np.max(np.abs(diff - diff[0]))), max_rel=float(rel.max()),
               lp_range=[float(lp_pymc.min()), float(lp_pymc.max())], ok=bool(rel.max() <= rtol),
               compile_s=compile_s)
    if verbose:
        print(f"{name} ({res['size']}): logp from {lp_pymc.min():.6g} to {lp_pymc.max():.6g}, "
              f"PyMC - Stan = {diff[0]:.10g} (constant), largest deviation {res['max_abs']:.3g} "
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
