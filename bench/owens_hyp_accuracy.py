"""Accuracy of the Owen's T and Gauss hypergeometric 2F1 kernels (issue #21).

Same method as bench/incomplete_accuracy.py: each function is compiled through the MOJO_ND
backend (SIMD lanes + scalar tail), evaluated on N points (default 20k per function) from wide
random and edge-case parameter sets, and compared against Decimal references from
bench/hiprec_ref.py (Owen's T: tanh-sinh quadrature of its positive integrands at 45 digits;
2F1: the defining series at 50+ digits, after Pfaff's transformation for z < 0), using all
CPU cores. The references agree with mpmath (quadrature, hyp2f1) to 1e-17 or better on the
spot checks in the PR. ulp error = |result - ref| / ulp(ref); relative error is also kept, and
SciPy's relative error on the same points is reported for comparison (both kernels are ports
of SciPy's own routines, so the two columns should be close).

Usage: python bench/owens_hyp_accuracy.py [--n 20000] [--funcs owens_t,hyp2f1]
                                          [--out bench/owens_hyp_accuracy.json] [--workers N]
"""
from __future__ import annotations

import argparse, json, math, os, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import hiprec_ref as hp  # noqa: E402

REF = {"owens_t": hp.owens_t_D, "hyp2f1": hp.hyp2f1_D}
FUNCS = list(REF)


def _logu(g, lo, hi, n):
    return np.exp(g.uniform(np.log(lo), np.log(hi), n))


def _sign(g, n):
    return np.where(g.random(n) < 0.5, -1.0, 1.0)


def point_sets(name, n, seed=0):
    """List of (label, args) with args a tuple of arrays, sizes summing to about n."""
    g = np.random.default_rng(seed)
    q = lambda f: max(1, int(n * f))  # noqa: E731
    sets = []
    if name == "owens_t":
        k = q(0.3)
        sets.append(("h in (-5, 5), a in (-1, 1)", (g.uniform(-5, 5, k), g.uniform(-1, 1, k))))
        k = q(0.25)
        sets.append(("h in (-5, 5), |a| in (1, 1e3)", (g.uniform(-5, 5, k), _sign(g, k) * _logu(g, 1, 1e3, k))))
        k = q(0.25)
        sets.append(("tails: |h| in (5, 37), a in (1e-3, 1e2)", (_sign(g, k) * g.uniform(5, 37, k), _logu(g, 1e-3, 1e2, k))))
        k = q(0.2)
        sets.append(("small h in (1e-6, 0.1), a in (1e-3, 1e4)", (_logu(g, 1e-6, 0.1, k), _logu(g, 1e-3, 1e4, k))))
        return sets
    if name == "hyp2f1":
        def abc(k, lo=-10, hi=10, clo=0.5, chi=10):
            return g.uniform(lo, hi, k), g.uniform(lo, hi, k), g.uniform(clo, chi, k)
        k = q(0.2)
        sets.append(("|z| < 0.5, a, b in (-10, 10), c in (0.5, 10)", (*abc(k), g.uniform(-0.5, 0.5, k))))
        k = q(0.15)
        sets.append(("z in (0.5, 0.9), a, b in (-5, 5), c in (0.5, 10)", (*abc(k, -5, 5), g.uniform(0.5, 0.9, k))))
        k = q(0.15)
        sets.append(("z in (0.9, 0.99), a, b in (-5, 5), c in (0.5, 10)", (*abc(k, -5, 5), g.uniform(0.9, 0.99, k))))
        k = q(0.1)
        a, b = g.uniform(-5, 5, k), g.uniform(-5, 5, k)
        c = a + b + g.integers(-3, 4, k)
        ok = c > 0.2
        sets.append(("z in (0.9, 0.99), integer c - a - b (digamma expansion)",
                     (a[ok], b[ok], c[ok], g.uniform(0.9, 0.99, k)[ok])))
        k = q(0.15)
        sets.append(("z in (-1, -0.5), a, b in (-5, 5), c in (0.5, 10)", (*abc(k, -5, 5), g.uniform(-1, -0.5, k))))
        k = q(0.15)
        sets.append(("z in (-50, -1), a, b in (-5, 5), c in (0.5, 10)", (*abc(k, -5, 5), -_logu(g, 1, 50, k))))
        k = q(0.05)
        sets.append(("polynomials: a in {-1, ..., -20}, b in (-10, 10), c in (0.5, 10), z in (-5, 1)",
                     (-g.integers(1, 21, k).astype(float), g.uniform(-10, 10, k), g.uniform(0.5, 10, k), g.uniform(-5, 1, k))))
        k = q(0.05)
        sets.append(("negative non-integer c in (-10, -0.5), a, b in (-5, 5), |z| < 0.9",
                     (g.uniform(-5, 5, k), g.uniform(-5, 5, k), g.integers(-10, 0, k) + g.uniform(0.05, 0.95, k),
                      g.uniform(-0.9, 0.9, k))))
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
        if r == 0:
            u[i] = rel[i] = 0.0 if y == 0 else math.inf
            continue
        u[i] = float(d / Decimal(math.ulp(abs(rf))))
        rel[i] = float(d / abs(r)) if abs(rf) >= 2.2250738585072014e-308 or u[i] > 1 else 0.0
    return u, rel


def compiled(name):
    import pytensor, pytensor.tensor as pt
    from pytensor_mojo.ndlinker import MOJO_ND
    if name == "hyp2f1":
        a, b, c, z = pt.dvectors("a", "b", "c", "z")
        return pytensor.function([a, b, c, z], pt.hyp2f1(a, b, c, z), mode=MOJO_ND)
    h, a = pt.dvectors("h", "a")
    return pytensor.function([h, a], pt.owens_t(h, a), mode=MOJO_ND)


def measure(name, n, workers=None, chunk=200):
    import scipy.special as sp
    f = compiled(name)
    rows = []
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as ex:
        for label, cols in point_sets(name, n):
            cols = tuple(np.ascontiguousarray(c, dtype=np.float64) for c in cols)
            ys = f(*cols)
            with np.errstate(all="ignore"):
                sy = getattr(sp, name)(*cols)
            parts = [(name, tuple(c[i:i + chunk] for c in cols), ys[i:i + chunk]) for i in range(0, len(ys), chunk)]
            sparts = [(name, tuple(c[i:i + chunk] for c in cols), sy[i:i + chunk]) for i in range(0, len(ys), chunk)]
            res = list(ex.map(_err_chunk, parts + sparts))
            u = np.concatenate([r[0] for r in res[:len(parts)]])
            rel = np.concatenate([r[1] for r in res[:len(parts)]])
            srel = np.concatenate([r[1] for r in res[len(parts):]])
            j = int(np.argmax(u))
            rows.append(dict(func=name, set=label, n=len(ys), max_ulp=float(u[j]), mean_ulp=float(u.mean()),
                             median_rel=float(np.median(rel)), frac_le_1=float(np.mean(u <= 1.0)),
                             max_rel=float(rel.max()), scipy_max_rel=float(srel.max()),
                             scipy_median_rel=float(np.median(srel)),
                             worst=[float(c[j]) for c in cols]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--funcs", default=",".join(FUNCS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "bench" / "owens_hyp_accuracy.json"))
    a = ap.parse_args()
    allrows = []
    for name in a.funcs.split(","):
        t = time.time()
        rows = measure(name, a.n, workers=a.workers)
        allrows += rows
        print(f"{name}: {sum(r['n'] for r in rows):,} points in {time.time() - t:.0f}s, "
              f"max rel {max(r['max_rel'] for r in rows):.2e}", flush=True)
    pathlib.Path(a.out).write_text(json.dumps(allrows, indent=1))
    print("| function | set | n | max ulp | mean ulp | <= 1 ulp | median rel | max rel | SciPy max rel | worst (args) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in allrows:
        print(f"| {r['func']} | {r['set']} | {r['n']:,} | {r['max_ulp']:.1f} | {r['mean_ulp']:.2f} | "
              f"{100 * r['frac_le_1']:.1f}% | {r['median_rel']:.1e} | {r['max_rel']:.1e} | {r['scipy_max_rel']:.1e} | "
              f"{', '.join(f'{v:.6g}' for v in r['worst'])} |")


if __name__ == "__main__":
    main()
