"""Accuracy of the Bessel J and K kernels (issue #19): J0, J1, Jv, Kve.

Same method as bench/special_fns_accuracy.py: each function is compiled through the MOJO_ND
backend (SIMD lanes + scalar tail), evaluated on N points (default 100k per function) from wide
random and edge-case sets, and compared against 40-digit Decimal references
(bench/hiprec_bessel.py) using all CPU cores. SciPy's error on the same points is measured too.

Error unit. Kve is positive and is measured in ulp of the result. J oscillates: past its turning
point (|x| > 8 for J0 and J1, |x| > |n| for J_n) the kernels, like SciPy's, are accurate to a few
ulp of the envelope sqrt(2 / (pi |x|)) rather than of J itself, whose relative error grows next
to each zero. There the error is measured in ulp of max(|J|, sqrt(2 / (pi |x|))); elsewhere in
ulp of |J| (so the first two zeros of J0 and J1, which the kernels factor out, are held to
relative accuracy).

Usage: python bench/bessel_jk_accuracy.py [--n 100000] [--funcs j0,j1,...]
                                          [--out bench/bessel_jk_accuracy.json] [--workers N]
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
import hiprec_bessel as hb  # noqa: E402

# name -> (kind, order)
SPEC = {"j0": ("j", 0), "j1": ("j", 1), "jv2": ("j", 2), "jv-3": ("j", -3), "jv10": ("j", 10), "jv50": ("j", 50),
        "kve0": ("k", 0), "kve1": ("k", 1), "kve2": ("k", 2), "kve7": ("k", 7),
        "kve50": ("k", 50), "kve0.5": ("k", 0.5), "kve2.5": ("k", 2.5), "kve-4.5": ("k", -4.5),
        "kve49.5": ("k", 49.5)}
FUNCS = list(SPEC)
J_ZEROS = {0: (2.404825557695773, 5.520078110286311), 1: (3.8317059702075125, 7.015586669815619)}


def _logu(g, lo, hi, n):
    return np.exp(g.uniform(np.log(lo), np.log(hi), n))


def point_sets(name, n, seed=0):
    g = np.random.default_rng(seed)
    q = lambda f: max(1, int(n * f))  # noqa: E731
    sgn = lambda k: np.where(g.random(k) < 0.5, -1.0, 1.0)  # noqa: E731
    kind, v = SPEC[name]
    if kind == "j" and v in (0, 1):
        zs = J_ZEROS[v]
        near = np.concatenate([z + g.uniform(-1e-3, 1e-3, q(0.05)) for z in zs])
        vnear = np.concatenate([z * (1 + g.uniform(-1e-12, 1e-12, q(0.05))) for z in zs])
        return [("uniform (-8, 8)", g.uniform(-8, 8, q(0.3))),
                ("first two zeros +- 1e-3", near),
                ("first two zeros, relative +- 1e-12", vnear),
                ("uniform 8 < abs(x) < 100, both signs", g.uniform(8, 100, q(0.2)) * sgn(q(0.2))),
                ("log-uniform abs(x) in (100, 1e300), both signs", _logu(g, 100, 1e300, q(0.1)) * sgn(q(0.1))),
                ("tiny abs(x) (1e-300..1e-3), both signs", _logu(g, 1e-300, 1e-3, q(0.1)) * sgn(q(0.1))),
                ("piece boundaries abs(x) = 1, 8", np.concatenate([c + g.uniform(-1e-3, 1e-3, q(0.05)) for c in (1.0, 8.0)])
                 * sgn(2 * q(0.05)))]
    if kind == "j":
        m = abs(v)
        sets = [("uniform 0 < abs(x) <= 2 (series), both signs", g.uniform(0, 2, q(0.2)) * sgn(q(0.2))),
                ("tiny abs(x) (1e-300..1e-3)", _logu(g, 1e-300, 1e-3, q(0.05)))]
        if m > 2:
            sets.append((f"uniform 2 < x < {m} (continued fraction)", g.uniform(2, m, q(0.25))))
        sets += [(f"uniform {m} < abs(x) < {m + 100} (recurrence), both signs",
                  g.uniform(m, m + 100, q(0.3)) * sgn(q(0.3))),
                 (f"log-uniform x in ({m + 100}, 1e300)", _logu(g, m + 100, 1e300, q(0.2)))]
        return sets
    return [("log-uniform x in (1e-300, 1)", _logu(g, 1e-300, 1, q(0.15))),
            ("uniform (0, 1]", g.uniform(1e-9, 1, q(0.2))),
            ("uniform (1, 4]", g.uniform(1, 4, q(0.2))),
            ("uniform (4, 100)", g.uniform(4, 100, q(0.2))),
            ("log-uniform x in (100, 1e300)", _logu(g, 100, 1e300, q(0.15))),
            ("piece boundaries x = 1, 4", np.concatenate([c + g.uniform(-1e-3, 1e-3, q(0.05)) for c in (1.0, 4.0)]))]


def ref(name, x):
    kind, v = SPEC[name]
    return hb.jn_D(v, x) if kind == "j" else hb.kve_D(v, x)


def scale_of(name, x, r):
    """The quantity whose ulp is the error unit (module docstring)."""
    kind, v = SPEC[name]
    if kind == "j" and abs(x) > max(abs(v), 8 if abs(v) <= 1 else 0):
        return max(abs(r), Decimal(2 / (math.pi * abs(x))).sqrt())
    return abs(r)


def _err_chunk(args):
    """ulp error per point for the compiled and the SciPy results (inf where wrong in kind)."""
    name, xs, cols = args
    out = [np.empty(len(xs)) for _ in cols]
    for i, x in enumerate(xs.tolist()):
        r = ref(name, x)
        try:
            rf = float(r)
        except OverflowError:
            rf = math.inf
        sc = scale_of(name, x, r)
        for col, o in zip(cols, out):
            y = float(col[i])
            if r == 0 or math.isinf(rf):
                o[i] = 0.0 if (y == rf or (y == 0 and rf == 0)) else math.inf
            elif math.isnan(y) or math.isinf(y):
                o[i] = math.inf
            else:
                o[i] = float(abs(Decimal(y) - r) / Decimal(math.ulp(float(sc))))
    return out


def compiled(name):
    import pytensor
    import pytensor.tensor as pt

    from pytensor_mojo.ndlinker import MOJO_ND
    kind, v = SPEC[name]
    x = pt.dvector("x")
    e = {("j", 0): pt.j0(x), ("j", 1): pt.j1(x)}.get((kind, v))
    if e is None:
        e = pt.jv(v, x) if kind == "j" else pt.kve(v, x)
    return pytensor.function([x], e, mode=MOJO_ND)


def scipy_fn(name):
    import scipy.special as sp
    kind, v = SPEC[name]
    return (lambda x: sp.jv(v, x)) if kind == "j" else (lambda x: sp.kve(v, x))


def measure(name, n, workers=None, chunk=2000):
    f, fs = compiled(name), scipy_fn(name)
    rows = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        for label, xs in point_sets(name, n):
            xs = np.ascontiguousarray(xs, dtype=np.float64)
            ys = f(xs)
            with np.errstate(all="ignore"):
                ss = fs(xs)
            parts = [(name, xs[i:i + chunk], (ys[i:i + chunk], ss[i:i + chunk])) for i in range(0, len(xs), chunk)]
            res = list(ex.map(_err_chunk, parts))
            u = np.concatenate([r[0] for r in res])
            us = np.concatenate([r[1] for r in res])
            j = int(np.argmax(u))
            rows.append({"func": name, "set": label, "n": len(xs), "max_ulp": float(u[j]), "mean_ulp": float(u.mean()),
                             "frac_le_1": float(np.mean(u <= 1.0)), "scipy_max_ulp": float(us.max()),
                             "worst_x": float(xs[j])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--funcs", default=",".join(FUNCS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "bench" / "bessel_jk_accuracy.json"))
    a = ap.parse_args()
    allrows = []
    for name in a.funcs.split(","):
        t = time.time()
        rows = measure(name, a.n, workers=a.workers)
        allrows += rows
        print(f"{name}: {sum(r['n'] for r in rows):,} points in {time.time() - t:.0f}s, "
              f"max {max(r['max_ulp'] for r in rows):.3f} ulp", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(allrows, indent=1))
    print("| function | set | n | max ulp | mean ulp | <= 1 ulp | SciPy max ulp | worst x |")
    print("|---|---|---|---|---|---|---|---|")
    for r in allrows:
        print(f"| {r['func']} | {r['set']} | {r['n']:,} | {r['max_ulp']:.3f} | {r['mean_ulp']:.3f} | "
              f"{100 * r['frac_le_1']:.2f}% | {r['scipy_max_ulp']:.3g} | {r['worst_x']:.17g} |")


if __name__ == "__main__":
    main()
