"""Accuracy of the Bessel I, trigamma, gamma, exp2, erfinv and erfcinv kernels (issues #19, #21).

Same method as bench/phase10_accuracy.py: each function is compiled through the MOJO_ND backend
(SIMD lanes + scalar tail), evaluated on N points (default 200k per function) from wide random
and edge-case sets, and compared against a 40-digit Decimal reference (bench/hiprec_ref.py)
using all CPU cores. ulp error = |result - ref| / ulp(ref); for subnormal results ulp(ref) is
the subnormal spacing. The relative error is also kept (trigamma at negative x is bounded in
relative terms, like psi).

Functions: i0e, i1e (PyMC's I0e / I1e ops), i0, i1 (PyTensor I0 / I1), ive2 (Ive with order 2,
used by grad(I1)), trigamma, gamma (libm tgamma per lane), exp2 (libm exp2 per lane), erfinv,
erfcinv.

Usage: python bench/special_fns_accuracy.py [--n 200000] [--funcs i0e,i1e,...]
                                            [--out bench/special_fns_accuracy.json] [--workers N]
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
from functools import partial

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import hiprec_ref as hp  # noqa: E402

REF = {"i0e": partial(hp.bessel_ie_D, 0), "i1e": partial(hp.bessel_ie_D, 1),
       "i0": partial(hp.bessel_i_D, 0), "i1": partial(hp.bessel_i_D, 1), "ive2": partial(hp.bessel_ie_D, 2),
       "trigamma": hp.trigamma_D, "gamma": hp.gamma_D, "exp2": hp.exp2_D,
       "erfinv": hp.erfinv_D, "erfcinv": hp.erfcinv_D,
       "polygamma2": partial(hp.polygamma_D, 2), "polygamma5": partial(hp.polygamma_D, 5)}
FUNCS = list(REF)


def _logu(g, lo, hi, n):
    return np.exp(g.uniform(np.log(lo), np.log(hi), n))


def point_sets(name, n, seed=0):
    """List of (label, x) with sizes summing to about n."""
    g = np.random.default_rng(seed)
    q = lambda f: max(1, int(n * f))  # noqa: E731
    sgn = lambda k: np.where(g.random(k) < 0.5, -1.0, 1.0)  # noqa: E731
    near = lambda cs, k, d=1e-3: np.concatenate([c + g.uniform(-d, d, k) for c in cs])  # noqa: E731
    if name in ("i0e", "i1e", "ive2"):
        return [("uniform (-8, 8) (Taylor piece)", g.uniform(-8, 8, q(0.3))),
                ("uniform 8 < abs(x) < 60, both signs", g.uniform(8, 60, q(0.3)) * sgn(q(0.3))),
                ("log-uniform abs(x) in (60, 1e300), both signs", _logu(g, 60, 1e300, q(0.2)) * sgn(q(0.2))),
                ("tiny abs(x) (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.1)) * sgn(q(0.1))),
                ("piece boundary abs(x) = 8, both signs", near((8.0,), q(0.1)) * sgn(q(0.1)))]
    if name in ("i0", "i1"):
        return [("uniform (-8, 8) (Taylor piece)", g.uniform(-8, 8, q(0.3))),
                ("uniform 8 < abs(x) < 700, both signs", g.uniform(8, 700, q(0.3)) * sgn(q(0.3))),
                ("near overflow, abs(x) in (700, 713.98)", g.uniform(700, 713.98, q(0.2)) * sgn(q(0.2))),
                ("tiny abs(x) (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.1)) * sgn(q(0.1))),
                ("piece boundary abs(x) = 8, both signs", near((8.0,), q(0.1)) * sgn(q(0.1)))]
    if name == "trigamma":
        return [("log-uniform [1e-300, 1e300]", _logu(g, 1e-300, 1e300, q(0.2))),
                ("uniform (0, 13)", g.uniform(1e-9, 13, q(0.4))),
                ("recurrence boundary 12", near((12.0,), q(0.1))),
                ("negative, >= 1e-3 from poles", -(np.floor(g.uniform(0, 20, q(0.3))) + g.uniform(1e-3, 1 - 1e-3, q(0.3))))]
    if name.startswith("polygamma"):
        # x^-(n+1) is subnormal beyond ~1e50 (order 5); those results are checked in the tests
        return [("log-uniform [1e-300, 1e50]", _logu(g, 1e-300, 1e50, q(0.2))),
                ("uniform (0, 30)", g.uniform(1e-9, 30, q(0.4))),
                ("negative, >= 1e-3 from poles", -(np.floor(g.uniform(0, 20, q(0.4))) + g.uniform(1e-3, 1 - 1e-3, q(0.4))))]
    if name == "gamma":
        return [("uniform (0, 171.6)", g.uniform(1e-9, 171.6, q(0.4))),
                ("uniform (0, 3)", g.uniform(1e-9, 3, q(0.2))),
                ("tiny x (1e-300..1e-3)", _logu(g, 1e-300, 1e-3, q(0.1))),
                ("negative, >= 1e-3 from poles", -(np.floor(g.uniform(0, 20, q(0.3))) + g.uniform(1e-3, 1 - 1e-3, q(0.3))))]
    if name == "exp2":
        return [("uniform (-1074, 1024)", g.uniform(-1074, 1023.99, q(0.5))),
                ("uniform (-1, 1)", g.uniform(-1, 1, q(0.5)))]
    if name == "erfinv":
        return [("uniform (-1, 1)", g.uniform(-1, 1, q(0.4))),
                ("near +-1: 1 - abs(y) log-uniform (1e-16, 0.5)", (1 - _logu(g, 1e-16, 0.5, q(0.3))) * sgn(q(0.3))),
                ("tiny abs(y) (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.1)) * sgn(q(0.1))),
                ("piece boundary abs(y) = 1/2, both signs", near((0.5,), q(0.2)) * sgn(q(0.2)))]
    if name == "erfcinv":
        return [("uniform (0, 2)", g.uniform(0, 2, q(0.3))),
                ("log-uniform z (1e-320, 0.5), incl. subnormal z", _logu(g, 1e-320, 0.5, q(0.3))),
                ("near 2: 2 - z, z log-uniform (2.3e-16, 0.5)", 2 - _logu(g, 2.3e-16, 0.5, q(0.2))),
                ("piece boundaries 0.5, 1.5", near((0.5, 1.5), q(0.1)))]
    raise KeyError(name)


def _err_chunk(args):
    """(ulp error, relative error) per point; inf where the result is wrong in kind."""
    name, xs, ys = args
    f = REF[name]
    u, rel = np.empty(len(xs)), np.empty(len(xs))
    for i, (x, y) in enumerate(zip(xs.tolist(), ys.tolist())):
        r = f(x)
        try:
            rf = float(r)
        except OverflowError:
            rf = math.inf if r > 0 else -math.inf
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
    from pymc.distributions.dist_math import i0e, i1e

    from pytensor_mojo.ndlinker import MOJO_ND
    x = pt.dvector("x")
    op = {"i0e": i0e, "i1e": i1e, "i0": pt.i0, "i1": pt.i1, "ive2": lambda v: pt.ive(2, v),
          "trigamma": pt.tri_gamma, "gamma": pt.gamma, "exp2": pt.exp2,
          "erfinv": pt.erfinv, "erfcinv": pt.erfcinv,
          "polygamma2": lambda v: pt.polygamma(2, v), "polygamma5": lambda v: pt.polygamma(5, v)}[name]
    return pytensor.function([x], op(x), mode=MOJO_ND)


def measure(name, n, workers=None, chunk=5000):
    f = compiled(name)
    rows = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        for label, xs in point_sets(name, n):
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
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--funcs", default=",".join(FUNCS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "bench" / "special_fns_accuracy.json"))
    a = ap.parse_args()
    allrows = []
    for name in a.funcs.split(","):
        t = time.time()
        rows = measure(name, a.n, workers=a.workers)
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
