"""Accuracy of the regularized incomplete gamma P, Q and beta I_x(a, b) kernels (issue #20).

Same method as bench/special_fns_accuracy.py, for two- and three-argument functions: each
function is compiled through the MOJO_ND backend (SIMD lanes + scalar tail), evaluated on N
points (default 40k per function) from wide random and edge-case parameter sets, and compared
against a 60-digit Decimal reference (bench/hiprec_ref.py: power series / Legendre continued
fraction for P and Q, the Lentz continued fraction for I_x) using all CPU cores. ulp error =
|result - ref| / ulp(ref); relative error is also kept, and SciPy's relative error on the same
points is reported for comparison.

Usage: python bench/incomplete_accuracy.py [--n 40000] [--funcs gammainc,gammaincc,betainc]
                                           [--out bench/incomplete_accuracy.json] [--workers N]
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

REF = {"gammainc": hp.gammainc_D, "gammaincc": hp.gammaincc_D, "betainc": hp.betainc_D}
FUNCS = list(REF)


def _logu(g, lo, hi, n):
    return np.exp(g.uniform(np.log(lo), np.log(hi), n))


def point_sets(name, n, seed=0):
    """List of (label, args) with args a tuple of arrays, sizes summing to about n."""
    g = np.random.default_rng(seed)
    q = lambda f: max(1, int(n * f))  # noqa: E731
    if name in ("gammainc", "gammaincc"):
        sets = []
        k = q(0.3)
        a = _logu(g, 1e-3, 1e3, k)
        sets.append(("a in (1e-3, 1e3), x = a e^U(-2, 2)", (a, a * np.exp(g.uniform(-2, 2, k)))))
        k = q(0.15)
        a = _logu(g, 1e-3, 1e2, k)
        sets.append(("tails: a in (1e-3, 1e2), x = a e^U(-6, 6)", (a, a * np.exp(g.uniform(-6, 6, k)))))
        k = q(0.15)
        sets.append(("x <= 1.1 (Q series), a in (1e-3, 2)", (_logu(g, 1e-3, 2, k), g.uniform(1e-6, 1.1, k))))
        k = q(0.1)
        sets.append(("tiny a (1e-12, 1e-3), x in (1e-4, 10)", (_logu(g, 1e-12, 1e-3, k), _logu(g, 1e-4, 10, k))))
        k = q(0.15)
        a = _logu(g, 7, 200, k)
        sets.append(("a in (7, 200), x within 3 sqrt(a) of a", (a, np.maximum(a + 3 * np.sqrt(a) * g.uniform(-1, 1, k), 1e-3))))
        k = q(0.15)
        a = _logu(g, 200, 1e5, k)
        sets.append(("large a (200, 1e5), x within 5 sqrt(a) of a", (a, a + 5 * np.sqrt(a) * g.uniform(-1, 1, k))))
        return sets
    if name == "betainc":
        sets = []
        k = q(0.3)
        sets.append(("a, b in (0.1, 100), x in (0, 1)", (_logu(g, 0.1, 100, k), _logu(g, 0.1, 100, k), g.uniform(0, 1, k))))
        k = q(0.15)
        sets.append(("small a or b: a, b in (1e-3, 2), x in (0, 1)",
                     (_logu(g, 1e-3, 2, k), _logu(g, 1e-3, 2, k), g.uniform(0, 1, k))))
        k = q(0.15)
        a, b = _logu(g, 1e-2, 5, k), _logu(g, 200, 1e5, k)
        sets.append(("one small, one large: a in (1e-2, 5), b in (200, 1e5), x = a/b e^U(-3, 3)",
                     (a, b, np.minimum(a / b * np.exp(g.uniform(-3, 3, k)), 0.999))))
        k = q(0.2)
        a, b = _logu(g, 7, 1e4, k), _logu(g, 7, 1e4, k)
        m = a / (a + b)
        sd = np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        sets.append(("a, b in (7, 1e4), x within 4 sd of the mean",
                     (a, b, np.clip(m + 4 * sd * g.uniform(-1, 1, k), 1e-300, 1 - 1e-16))))
        k = q(0.2)
        sets.append(("tails: a, b in (0.5, 50), x log-uniform (1e-8, 1) or 1 - that",
                     (_logu(g, 0.5, 50, k), _logu(g, 0.5, 50, k),
                      np.where(g.random(k) < 0.5, _logu(g, 1e-8, 1, k), 1 - _logu(g, 1e-8, 1, k)))))
        return sets
    raise KeyError(name)


def _err_chunk(args):
    """(ulp error, relative error) per point; inf where the result is wrong in kind."""
    name, cols, ys = args
    f = REF[name]
    u, rel = np.empty(len(ys)), np.empty(len(ys))
    for i, (pt, y) in enumerate(zip(zip(*[c.tolist() for c in cols]), ys.tolist())):
        r = f(*pt)
        rf = float(r)
        if math.isnan(y) or math.isinf(y):
            u[i] = rel[i] = math.inf
            continue
        d = abs(Decimal(y) - r)
        u[i] = float(d / Decimal(math.ulp(abs(rf))))   # ulp(0) is the subnormal spacing
        # below the normal range only the absolute error (in subnormal ulps) is meaningful
        rel[i] = float(d / abs(r)) if abs(rf) >= 2.2250738585072014e-308 or u[i] > 1 else 0.0
    return u, rel


def compiled(name):
    import pytensor
    import pytensor.tensor as pt

    from pytensor_mojo.ndlinker import MOJO_ND
    if name == "betainc":
        a, b, x = pt.dvectors("a", "b", "x")
        return pytensor.function([a, b, x], pt.betainc(a, b, x), mode=MOJO_ND)
    a, x = pt.dvectors("a", "x")
    return pytensor.function([a, x], getattr(pt, name)(a, x), mode=MOJO_ND)


def measure(name, n, workers=None, chunk=500):
    import scipy.special as sp
    f = compiled(name)
    rows = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        for label, cols in point_sets(name, n):
            cols = tuple(np.ascontiguousarray(c, dtype=np.float64) for c in cols)
            ys = f(*cols)
            sy = getattr(sp, name)(*cols)
            parts = [(name, tuple(c[i:i + chunk] for c in cols), ys[i:i + chunk]) for i in range(0, len(ys), chunk)]
            sparts = [(name, tuple(c[i:i + chunk] for c in cols), sy[i:i + chunk]) for i in range(0, len(ys), chunk)]
            res = list(ex.map(_err_chunk, parts + sparts))
            u = np.concatenate([r[0] for r in res[:len(parts)]])
            rel = np.concatenate([r[1] for r in res[:len(parts)]])
            srel = np.concatenate([r[1] for r in res[len(parts):]])
            j = int(np.argmax(u))
            bulk = np.abs(ys) >= 1e-20     # below that the error grows like |ln result| eps
            rows.append({"func": name, "set": label, "n": len(ys), "max_ulp": float(u[j]), "mean_ulp": float(u.mean()),
                             "max_ulp_bulk": float(u[bulk].max()) if bulk.any() else 0.0,
                             "frac_le_1": float(np.mean(u <= 1.0)), "max_rel": float(rel.max()),
                             "scipy_max_rel": float(srel[np.isfinite(srel)].max()) if np.isfinite(srel).any() else math.inf,
                             "worst": [float(c[j]) for c in cols]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--funcs", default=",".join(FUNCS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "bench" / "incomplete_accuracy.json"))
    a = ap.parse_args()
    allrows = []
    for name in a.funcs.split(","):
        t = time.time()
        rows = measure(name, a.n, workers=a.workers)
        allrows += rows
        print(f"{name}: {sum(r['n'] for r in rows):,} points in {time.time() - t:.0f}s, "
              f"max rel {max(r['max_rel'] for r in rows):.2e}", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(allrows, indent=1))
    print("| function | set | n | max ulp | max ulp, result >= 1e-20 | mean ulp | <= 1 ulp | max rel | SciPy max rel | worst (args) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in allrows:
        print(f"| {r['func']} | {r['set']} | {r['n']:,} | {r['max_ulp']:.1f} | {r['max_ulp_bulk']:.1f} | {r['mean_ulp']:.2f} | "
              f"{100 * r['frac_le_1']:.1f}% | {r['max_rel']:.1e} | {r['scipy_max_rel']:.1e} | "
              f"{', '.join(f'{v:.6g}' for v in r['worst'])} |")


if __name__ == "__main__":
    main()
