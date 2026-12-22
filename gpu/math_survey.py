"""Which scalar math functions compile and run correctly inside a GPU kernel (issue #61).

For every function and precision this builds a one-line kernel ``o[i] = f(a[i])``, runs it on
the GPU of this machine and compares the result with SciPy in float64. Three sources are tried:

* ``std``      the function of that name in Mojo's ``std.math``;
* ``prelude``  the CPU generator's own float64 implementation (``mojo_math``), compiled for the
               device unchanged (float64 only);
* ``device``   ``pytensor_mojo.gpu_math``, the implementations the GPU generator uses.

Usage: python gpu/math_survey.py [--float64] [--sources std,prelude,device] [--json out.json]
Prints one row per function: ``ok`` with the largest relative error, ``wrong`` (it ran but is
off by more than the tolerance), or ``no`` with the compiler's reason.
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.special as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

POS = np.r_[np.geomspace(1e-3, 60.0, 40), 0.5, 1.0, 1.5, 2.0, 3.0, 12.0]
REAL = np.r_[-POS[::3], 0.0, POS[::3]]
UNIT = np.linspace(-0.98, 0.98, 41)
SMALL = np.r_[-np.geomspace(1e-4, 20.0, 20), 0.0, np.geomspace(1e-4, 20.0, 20)]

# name -> (reference, inputs)
FUNCS = {
    "exp": (np.exp, SMALL), "log": (np.log, POS), "log1p": (np.log1p, np.r_[-0.9, -0.5, SMALL[SMALL > -1], 1e-7, -1e-7, 3e-11, -3e-11]),
    "expm1": (np.expm1, np.r_[SMALL, 1e-7, -1e-7, 3e-11, -3e-11]), "sqrt": (np.sqrt, POS), "sin": (np.sin, REAL), "cos": (np.cos, REAL),
    "tan": (np.tan, UNIT), "tanh": (np.tanh, SMALL), "sinh": (np.sinh, SMALL), "cosh": (np.cosh, SMALL),
    "atan": (np.arctan, REAL), "asin": (np.arcsin, UNIT), "acos": (np.arccos, UNIT),
    "erf": (sp.erf, SMALL), "erfc": (sp.erfc, SMALL[SMALL < 8]), "lgamma": (sp.gammaln, POS),
    "gamma": (sp.gamma, POS[POS < 30]), "log2": (np.log2, POS), "log10": (np.log10, POS),
    "floor": (np.floor, REAL), "ceil": (np.ceil, REAL),
    "erfcx": (sp.erfcx, np.r_[SMALL[SMALL > -9], 30.0, 200.0]), "psi": (sp.psi, POS), "trigamma": (lambda x: sp.polygamma(1, x), POS),
    "erfinv": (sp.erfinv, UNIT), "erfcinv": (sp.erfcinv, UNIT + 1.0),
    "log1mexp": (lambda x: np.where(x > -np.log(2), np.log(-np.expm1(x)), np.log1p(-np.exp(x))), -POS),
    "asinh": (np.arcsinh, REAL), "acosh": (np.arccosh, 1.0 + POS), "atanh": (np.arctanh, UNIT),
    "exp2": (np.exp2, SMALL), "trunc": (np.trunc, REAL * 1.37), "round": (np.round, np.r_[REAL * 1.37, 0.5, 1.5, 2.5, -0.5, -2.5]),
    "rint": (np.rint, np.r_[REAL * 1.37, 0.5, 1.5, 2.5, -0.5, -2.5]), "sign": (np.sign, REAL),
}
FUNCS["round"] = (lambda x: np.sign(x) * np.floor(np.abs(x) + 0.5), FUNCS["round"][1])
FUNCS["psi"] = (sp.psi, np.r_[POS, -0.5, -1.3, -7.75])
FUNCS["trigamma"] = (lambda x: sp.polygamma(1, x), POS)
STD = ["exp", "log", "log1p", "expm1", "sqrt", "sin", "cos", "tan", "tanh", "sinh", "cosh", "atan", "asin",
       "acos", "erf", "erfc", "lgamma", "gamma", "log2", "log10", "floor", "ceil"]
PRELUDE = {"exp": "sexp", "log": "slog", "log1p": "slog1p", "expm1": "sexpm1", "lgamma": "slgamma",
           "psi": "spsi", "erf": "serf", "erfc": "serfc", "erfcx": "serfcx", "trigamma": "strigamma",
           "erfinv": "serfinv", "erfcinv": "serfcinv"}

PROGRAM = """from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext
{imports}
{defs}

def k(a: Pointer[{T}, MutAnyOrigin], o: Pointer[{T}, MutAnyOrigin], n: Int32):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i < Int(n):
        var x = a[unsafe_offset=i]
        o[unsafe_offset=i] = {call}


def main() raises:
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[DType.{dt}]({n})
    var o = ctx.enqueue_create_buffer[DType.{dt}]({n})
    with a.map_to_host() as h:
{fill}
    ctx.enqueue_function[k](a.unsafe_ptr(), o.unsafe_ptr(), Int32({n}), grid_dim=1, block_dim={n})
    ctx.synchronize()
    with o.map_to_host() as h:
        for i in range({n}):
            print("R", h[i])
"""


def program(source, fn, dtype):
    T = {"float32": "Float32", "float64": "Float64"}[dtype]
    x = FUNCS[fn][1].astype(dtype)
    imports, defs = "", ""
    if source == "std":
        imports, call = f"from std.math import {fn}", f"{fn}(x)"
    elif source == "prelude":
        from pytensor_mojo import mojo_math as mm
        from pytensor_mojo import ndcodegen as nd
        defs = nd.HEADER.replace("{W}", str(nd.W)) + mm.prelude()
        call = f"{PRELUDE[fn]}[1](SIMD[DType.float64, 1](x))[0]"
    else:
        from pytensor_mojo import gpu_math
        defs = gpu_math.source(dtype)
        call = f"{gpu_math.NAMES[fn]}(x)"
    fill = "\n".join(f"        h[{i}] = {T}({float(v)!r})" for i, v in enumerate(x))
    return PROGRAM.format(imports=imports, defs=defs, T=T, dt=dtype, n=len(x), fill=fill, call=call), x


def check(source, fn, dtype, tmp):
    src, x = program(source, fn, dtype)
    path = pathlib.Path(tmp) / f"{source}_{fn}_{dtype}.mojo"
    path.write_text(src)
    try:
        r = subprocess.run(["mojo", "run", str(path)], check=False, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"status": "no", "reason": "compile timed out"}
    if r.returncode:
        err = r.stderr + r.stdout
        m = re.search(r"(constraint failed: .*|error: .*)", err)
        return {"status": "no", "reason": (m.group(1) if m else err.strip()[-200:])[:160]}
    got = np.array([float(ln.split()[1]) for ln in r.stdout.splitlines() if ln.startswith("R ")])
    ref = FUNCS[fn][0](x.astype(np.float64))
    err = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-300 if dtype == "float64" else 1e-30)
    err = np.where(np.abs(ref) < (1e-12 if dtype == "float64" else 1e-5), np.abs(got - ref), err)
    worst = float(np.nanmax(np.where(np.isfinite(got) == np.isfinite(ref), err, np.inf)))
    tol = 1e-9 if dtype == "float64" else 2e-4
    return {"status": "ok" if worst < tol else "wrong", "max_rel_err": worst,
                "at": float(x[int(np.nanargmax(np.where(np.isfinite(err), err, np.inf)))])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--float64", action="store_true")
    ap.add_argument("--sources", default="std,device")
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    dtype = "float64" if a.float64 else "float32"
    jobs = []
    for s in a.sources.split(","):
        if s == "std":
            names = STD
        elif s == "prelude":
            names = list(PRELUDE) if a.float64 else []
        else:
            from pytensor_mojo import gpu_math
            names = list(gpu_math.NAMES)
        jobs += [(s, f) for f in names if not a.only or f in a.only.split(",")]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda j: check(j[0], j[1], dtype, tmp), jobs))
    rows = [dict(source=s, function=f, dtype=dtype, **r) for (s, f), r in zip(jobs, res)]
    for r in rows:
        tail = f"max rel err {r['max_rel_err']:.1e} at x={r['at']:g}" if "max_rel_err" in r else r["reason"]
        print(f"{r['source']:<8} {r['function']:<9} {dtype}  {r['status']:<5} {tail}", flush=True)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rows, indent=1))
