"""Phase 10: accuracy of the vectorized psi, erf, erfc, erfcx (pytensor_mojo.mojo_math).

Same method as bench/phase7_accuracy.py: each function is compiled through the MOJO_ND backend
(SIMD lanes + scalar tail), evaluated on N points (default 10M per function) from wide random
and edge-case sets, and compared against a 40-digit Decimal reference (bench/hiprec_ref.py)
using all CPU cores. ulp error = |result - ref| / ulp(ref); for subnormal results ulp(ref) is
the subnormal spacing. The relative error is also kept, because psi at negative x is bounded in
relative terms (its condition number grows near the poles).

Usage: python bench/phase10_accuracy.py [--n 10000000] [--funcs psi,erf,erfc,erfcx]
                                        [--out bench/phase10_accuracy.json] [--workers N]
                                        [--only SET-PREFIX]
With PYTENSOR_MOJO_LIBM=1 it measures the per-lane implementations instead, for example
the previous psi on its negative-x set:
  PYTENSOR_MOJO_LIBM=1 python bench/phase10_accuracy.py --funcs psi --only negative \
      --out bench/phase10_psi_negative_libm.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import hiprec_ref as hp  # noqa: E402

PSI_ROOT = 1.4616321449683622
REF = {"psi": hp.psi_D, "erf": hp.erf_D, "erfc": hp.erfc_D, "erfcx": hp.erfcx_D}
FUNCS = list(REF)


def _logu(g, lo, hi, n):
    return np.exp(g.uniform(np.log(lo), np.log(hi), n))


def point_sets(name, n, seed=0):
    """List of (label, x) with sizes summing to about n."""
    g = np.random.default_rng(seed)
    q = lambda f: max(1, int(n * f))  # noqa: E731
    sgn = lambda k: np.where(g.random(k) < 0.5, -1.0, 1.0)  # noqa: E731
    near = lambda cs, k, d=1e-3: np.concatenate([c + g.uniform(-d, d, k) for c in cs])  # noqa: E731
    if name == "psi":
        return [("log-uniform [1e-300, 1e300]", _logu(g, 1e-300, 1e300, q(0.2))),
                ("uniform (0, 12)", g.uniform(1e-9, 12, q(0.4))),
                ("near root 1.4616 (log-spaced offsets 1e-16..0.3)", PSI_ROOT + _logu(g, 1e-16, 0.3, q(0.1)) * sgn(q(0.1))),
                ("piece boundaries 1, 2, 10", near((1.0, 2.0, 10.0), q(0.0334))),
                ("negative, >= 1e-3 from poles", -(np.floor(g.uniform(0, 20, q(0.2))) + g.uniform(1e-3, 1 - 1e-3, q(0.2))))]
    if name == "erf":
        return [("uniform (-6, 6)", g.uniform(-6, 6, q(0.4))),
                ("uniform (-1, 1)", g.uniform(-1, 1, q(0.2))),
                ("tiny |x| (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.2)) * sgn(q(0.2))),
                ("piece boundaries 0.84375, 1.25, 2.857, 6, both signs",
                 near((0.84375, 1.25, 2.857142857142857, 6.0), q(0.05)) * sgn(4 * q(0.05)))]
    if name == "erfc":
        return [("uniform (-6, 1)", g.uniform(-6, 1, q(0.2))),
                ("uniform (1, 5)", g.uniform(1, 5, q(0.2))),
                ("deep tail (5, 27.3), incl. subnormal results", g.uniform(5, 27.3, q(0.3))),
                ("tiny |x| (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.1)) * sgn(q(0.1))),
                ("piece boundaries 0.25, 0.84375, 1.25, 2.857, both signs",
                 near((0.25, 0.84375, 1.25, 2.857142857142857), q(0.05)) * sgn(4 * q(0.05)))]
    if name == "erfcx":
        return [("uniform (-26.5, 1.25)", g.uniform(-26.5, 1.25, q(0.25))),
                ("uniform (1.25, 28)", g.uniform(1.25, 28, q(0.25))),
                ("log-uniform (28, 1e300)", _logu(g, 28, 1e300, q(0.2))),
                ("tiny |x| (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.1)) * sgn(q(0.1))),
                ("piece boundaries 0.84375, 1.25, 2.857, 28", near((0.84375, 1.25, 2.857142857142857, 28.0), q(0.05)))]
    raise KeyError(name)


def _err_chunk(args):
    """(ulp error, relative error) per point; inf where the result is wrong in kind."""
    name, xs, ys = args
    f = REF[name]
    u, rel = np.empty(len(xs)), np.empty(len(xs))
    for i, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
        r = f(x)
        rf = float(r)
        if r == 0 or math.isinf(rf):          # exact zero, or the reference overflows double
            ok = (y == rf) or (math.isinf(rf) and math.isinf(y) and (y > 0) == (rf > 0))
            u[i] = rel[i] = 0.0 if ok else math.inf
            continue
        if math.isnan(y) or math.isinf(y):
            u[i] = rel[i] = math.inf
            continue
        d = abs(Decimal(y) - r)
        u[i] = float(d / Decimal(math.ulp(abs(rf))))
        rel[i] = float(d / abs(r))
    return u, rel


def compiled(name):
    import pytensor
    import pytensor.tensor as pt

    from pytensor_mojo.ndlinker import MOJO_ND
    x = pt.dvector("x")
    op = {"psi": pt.psi, "erf": pt.erf, "erfc": pt.erfc, "erfcx": pt.erfcx}[name]
    return pytensor.function([x], op(x), mode=MOJO_ND)


def measure(name, n, workers=None, chunk=20000, only=None):
    f = compiled(name)
    rows = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        for label, xs in point_sets(name, n):
            if only and not label.startswith(only):
                continue
            xs = np.ascontiguousarray(xs, dtype=np.float64)
            ys = f(xs)
            parts = [(name, xs[i:i + chunk], ys[i:i + chunk]) for i in range(0, len(xs), chunk)]
            res = list(ex.map(_err_chunk, parts))
            u = np.concatenate([r[0] for r in res])
            rel = np.concatenate([r[1] for r in res])
            j = int(np.argmax(u))
            rows.append({"func": name, "set": label, "n": len(xs), "max_ulp": float(u[j]), "mean_ulp": float(u.mean()),
                             "frac_le_half": float(np.mean(u <= 0.5)), "frac_le_1": float(np.mean(u <= 1.0)),
                             "max_rel": float(rel.max()), "worst_x": float(xs[j])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000_000)
    ap.add_argument("--funcs", default=",".join(FUNCS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--only", default=None, help="measure only the sets whose label starts with this")
    ap.add_argument("--out", default=str(ROOT / "bench" / "phase10_accuracy.json"))
    a = ap.parse_args()
    allrows = []
    for name in a.funcs.split(","):
        t = time.time()
        rows = measure(name, a.n, workers=a.workers, only=a.only)
        allrows += rows
        print(f"{name}: {sum(r['n'] for r in rows):,} points in {time.time() - t:.0f}s, "
              f"max {max(r['max_ulp'] for r in rows):.3f} ulp", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(allrows, indent=1))
    print("| function | set | n | max ulp | mean ulp | <= 0.5 ulp | max rel | worst x |")
    print("|---|---|---|---|---|---|---|---|")
    for r in allrows:
        print(f"| {r['func']} | {r['set']} | {r['n']:,} | {r['max_ulp']:.3f} | {r['mean_ulp']:.3f} | "
              f"{100 * r['frac_le_half']:.2f}% | {r['max_rel']:.2e} | {r['worst_x']:.17g} |")


if __name__ == "__main__":
    main()
