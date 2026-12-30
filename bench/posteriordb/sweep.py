"""posteriordb coverage sweep for the ndcodegen backend.

For each hand-ported posterior in ``models.MODELS``:

1. build the PyMC model and list the ops ``ndcodegen`` cannot emit (``missing_ops``);
2. if nothing is missing, compile it through ``ndcodegen`` and check logp / dlogp against
   PyMC at rtol 1e-10 on 20 points (looser only where the port documents why, ``Port.rtol``);
3. sample it with ``pytensor_mojo.sample`` and with nutpie (4 chains, 1000 tune + 1000 draws,
   same seed), time both, and compare each with the posteriordb reference draws: every
   parameter mean must lie within ``Z_TOL`` combined MCSEs of the reference mean and the max
   R-hat must be below ``RHAT_TOL``. Bulk ESS and divergences are reported.

Outputs: ``bench/posteriordb_results.json`` and the generated tables
``docs/_generated/posteriordb_coverage.md`` and ``docs/_generated/posteriordb_ranking.md``.

Usage::

    python bench/posteriordb/sweep.py --fetch          # shallow sparse clone at PINNED_SHA into .cache/posteriordb
    python bench/posteriordb/sweep.py                  # full sweep (about 25 minutes; diamonds alone is about 10)
    python bench/posteriordb/sweep.py --no-sample      # coverage and PyMC checks only
    python bench/posteriordb/sweep.py --resume --out run.json  # continue a compatible local sweep
    python bench/posteriordb/sweep.py --tables-only    # regenerate tables from the JSON
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "bench")]
import benchmark_source  # noqa: E402
import models as M  # noqa: E402

OUT_JSON = ROOT / "bench" / "posteriordb_results.json"
GEN = ROOT / "docs" / "_generated"
Z_TOL = 4.5          # |mean - ref mean| / sqrt(mcse^2 + mcse_ref^2), per parameter
RHAT_TOL = 1.05      # and every chain must have mixed: max R-hat below this
RTOL = 1e-10
REPO = "https://github.com/stan-dev/posteriordb.git"
# The posteriordb commit the ports and their reference draws are read from: the head of
# master on 2026-09-25 (merge of stan-dev/posteriordb#332). CI caches .cache/posteriordb on
# the hash of this file, so changing the SHA here fetches the data again.
PINNED_SHA = "91027f9cdd13b7e76283fec3f2898f59d4b83ec4"


# ------------------------------------------------------------------ fetching
def fetch(dest: pathlib.Path, sha: str = PINNED_SHA):
    """Shallow, sparse, blob-less clone of posteriordb at ``sha`` with only the files the sweep reads."""
    dest = dest.resolve()
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(dest)],
                       check=True)
    git = ["git", "-C", str(dest)]
    have = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if have != sha:
        subprocess.run(git + ["fetch", "--depth", "1", "origin", sha], check=True)
    pats = ["/posterior_database/posteriors/", "/posterior_database/models/stan/",
            "/posterior_database/models/info/", "/posterior_database/data/info/"]
    subprocess.run(git + ["sparse-checkout", "set", "--no-cone", *pats], check=True)
    subprocess.run(git + ["checkout", "--detach", sha], check=True)
    for name in M.MODELS:
        info = json.loads((dest / "posterior_database" / "posteriors" / f"{name}.json").read_text())
        ref = info["reference_posterior_name"]
        pats += [f"/posterior_database/data/data/{info['data_name']}.json.zip",
                 f"/posterior_database/reference_posteriors/draws/draws/{ref}.json.zip",
                 f"/posterior_database/reference_posteriors/draws/info/{ref}.info.json"]
    subprocess.run(git + ["sparse-checkout", "set", "--no-cone", "--stdin"],
                   input="\n".join(pats) + "\n", text=True, check=True)
    head = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != sha:
        raise SystemExit(f"posteriordb checkout is at {head}, expected {sha}")
    print(f"posteriordb at {head}")


# ------------------------------------------------------------------ pieces
def symbol(name: str) -> str:
    return "pdb_" + re.sub(r"[^a-z0-9]", "", name.split("-", 1)[1].lower())[:24]


def optimized_graph(model):
    import pytensor
    from pytensor.compile.mode import Mode

    from pytensor_mojo.ndlinker import QUERY, _Capture, flat_logp_grad
    q, lp, g, dim = flat_logp_grad(model)
    _Capture.sink.clear()
    pytensor.function([q], [lp, g], mode=Mode(_Capture(), QUERY))
    return _Capture.sink[-1], dim


def check_vs_pymc(model, so, sym, data, dim, n_points=20, seed=42, rtol=RTOL, ref_mode=None):
    """Generated logp / dlogp vs PyMC's compile_logp / compile_dlogp on ``n_points`` points.

    Points are drawn around the initial point in the unconstrained space at four scales.
    Returns a dict with the worst relative errors and whether every point matched at
    ``rtol`` (RTOL unless the port documents a looser one, see ``models.Port.rtol``).
    """
    from pymc.blocking import DictToArrayBijection, RaveledVars

    from pytensor_mojo.ndlinker import CapiModel
    cm = CapiModel(so, sym, data)
    kw = {} if ref_mode is None else {"mode": ref_mode}
    lpf, dlf = model.compile_logp(**kw), model.compile_dlogp(**kw)
    ip = model.initial_point()
    rv = DictToArrayBijection.map({v.name: ip[v.name] for v in model.value_vars})
    rng = np.random.default_rng(seed)
    scales = np.repeat([0.1, 0.3, 0.6, 1.0], n_points // 4)
    worst_lp = worst_g = 0.0
    ok = True
    n_finite = n_nonfinite_grad = 0
    why = []        # first reasons for a mismatch, for the record
    for s in scales:
        x = rv.data + rng.normal(scale=s, size=dim)
        pt = DictToArrayBijection.rmap(RaveledVars(x, rv.point_map_info))
        rc, lp, g = cm(x)
        lp_ref, g_ref = float(lpf(pt)), np.asarray(dlf(pt))
        if not np.isfinite(lp_ref):
            if not ((rc != 0) or not np.isfinite(lp)):
                ok = False
                why.append(f"scale {s}: PyMC logp {lp_ref}, ours finite {lp}")
            continue
        n_finite += 1
        if rc != 0:
            ok = False
            why.append(f"scale {s}: status {rc} where PyMC logp is finite")
            continue
        e_lp = abs(lp - lp_ref) / max(abs(lp_ref), 1e-300)
        # Gradient entries that are NaN or inf in PyMC's own dlogp (for example an HSGP
        # spectral density that underflows far from the initial point) must be non-finite
        # in the same coordinates, with the same value; the rest are compared as usual.
        fin = np.isfinite(g_ref)
        same_nonfinite = bool(np.array_equal(fin, np.isfinite(g))
                              and np.array_equal(g[~fin], g_ref[~fin], equal_nan=True))
        if not fin.all():
            n_nonfinite_grad += 1
        scale = max(1.0, float(np.max(np.abs(g_ref[fin])))) if fin.any() else 1.0
        # relative error per coordinate, floored at 1e-3 of the largest gradient entry
        e_g = float(np.max(np.abs(g[fin] - g_ref[fin]) / np.maximum(np.abs(g_ref[fin]), 1e-3 * scale))) \
            if fin.any() else 0.0
        # same criterion as tests/test_phase4_models.py
        g_ok = same_nonfinite and np.allclose(g[fin], g_ref[fin], rtol=rtol, atol=10 * rtol * scale)  # 1e-9 * scale
        worst_lp, worst_g = max(worst_lp, e_lp), max(worst_g, e_g if np.isfinite(e_g) else 0.0)
        if not (e_lp <= rtol and g_ok):
            ok = False
            bad = np.flatnonzero(~np.isclose(g, g_ref, rtol=rtol, atol=10 * rtol * scale, equal_nan=True))
            why.append(f"scale {s}: logp rel err {e_lp:.2e}, gradient coords {bad[:5].tolist()}"
                       + ("" if same_nonfinite else " (non-finite entries differ)"))
    return {"match": bool(ok and n_finite > 0), "n_points": len(scales), "n_finite": n_finite, "rtol": rtol,
                "max_rel_err_logp": worst_lp, "max_rel_err_grad": worst_g, "n_nonfinite_grad": n_nonfinite_grad,
                "mismatch": why[:3]}


def _summ(post: dict) -> dict:
    """{stan name: (chains, draws)} -> per-parameter mean, mcse, ess_bulk, rhat."""
    import arviz_stats as azs
    out = {}
    for k, x in post.items():
        x = np.asarray(x, dtype=float)
        out[k] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "mcse": float(azs.mcse(x)),
                      "ess_bulk": float(azs.ess(x, method="bulk")), "rhat": float(azs.rhat(x))}
    return out


def compare_reference(post: dict, ref_summ: dict) -> dict:
    s = _summ({k: v for k, v in post.items() if k in ref_summ})
    zs = {}
    for k, r in ref_summ.items():
        if k not in s:
            continue
        den = np.hypot(s[k]["mcse"], r["mcse"])
        zs[k] = float(abs(s[k]["mean"] - r["mean"]) / den) if den > 0 else float("inf")
    worst = max(zs, key=zs.get) if zs else None
    st = {"n_params": len(zs), "missing_params": sorted(set(ref_summ) - set(s)),
              "max_z": zs[worst] if worst else None, "worst_param": worst,
              "max_rhat": max(v["rhat"] for v in s.values()), "min_ess_bulk": min(v["ess_bulk"] for v in s.values())}
    return set_match(st)


def set_match(st):
    """Reference match: all reference parameters present, every mean within Z_TOL MCSEs, R-hat < RHAT_TOL."""
    st["means_match"] = bool(st["n_params"]) and not st["missing_params"] and st["max_z"] < Z_TOL
    st["match"] = st["means_match"] and st["max_rhat"] < RHAT_TOL
    return st


def _post_from_tree(tree) -> dict:
    p = tree["posterior"]
    return M.stan_names({k: np.asarray(p[k].values) for k in p.data_vars})


def sample_mojo(model, sym, chains, tune, draws, seed, reps, init="jitter+adapt_diag"):
    """pytensor_mojo.sample once for the posterior, plus ``reps - 1`` timing-only runs."""
    from pytensor_mojo.sample import sample
    t = time.perf_counter()
    dt = sample(model, chains=chains, tune=tune, draws=draws, seed=seed, name=sym, init=init)
    wall = time.perf_counter() - t
    secs = [float(dt.attrs["sampling_time"])]
    for k in range(1, reps):
        raw = sample(model, chains=chains, tune=tune, draws=draws, seed=seed + k, name=sym, init=init,
                     return_raw=True)
        secs.append(float(raw["sample_seconds"]))
    div = int(np.asarray(dt["sample_stats"]["diverging"].values).sum())
    return _post_from_tree(dt), {"sampler_s": float(np.median(secs)), "sampler_s_runs": secs, "wall_s": wall,
                                     "divergences": div}


def sample_nutpie(model, chains, tune, draws, seed, reps):
    """nutpie (numba) once for the posterior, then ``reps`` sampler-only (raw trace) timing runs."""
    import nutpie
    t = time.perf_counter()
    cm = nutpie.compile_pymc_model(model, backend="numba")
    compile_s = time.perf_counter() - t
    t = time.perf_counter()
    tr = nutpie.sample(cm, chains=chains, tune=tune, draws=draws, seed=seed, cores=chains, progress_bar=False)
    full = time.perf_counter() - t
    secs = []
    for k in range(reps):
        t = time.perf_counter()
        nutpie.sample(cm, chains=chains, tune=tune, draws=draws, seed=seed + k, cores=chains, progress_bar=False,
                      return_raw_trace=True)
        secs.append(time.perf_counter() - t)
    div = int(np.asarray(tr["sample_stats"]["diverging"].values).sum())
    return _post_from_tree(tr), {"sampler_s": float(np.median(secs)), "sampler_s_runs": secs, "wall_s": full,
                                     "compile_s": compile_s, "divergences": div}


# ------------------------------------------------------------------ one model
def run_one(name, do_sample=True, chains=4, tune=1000, draws=1000, seed=1, reps=3, *, port=None):
    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import compile_model_capi
    if port is None:
        port = M.MODELS[name]
    elif do_sample:
        raise ValueError("Supplemental ports require do_sample=False because they lack reference draws")
    res = {"posterior": name, "family": port.family, "notes": port.notes, "symbol": symbol(name)}
    model = port.build(M.load_data(name))
    fg, dim = optimized_graph(model)
    mt, ms = missing_ops(fg)
    # baseline: the same census with the sweep's extension ops (ndcodegen_ext) switched off
    from pytensor_mojo import ndcodegen_ext
    ndcodegen_ext.DISABLED, was = True, ndcodegen_ext.DISABLED
    try:
        bt, bs = missing_ops(fg)
    finally:
        ndcodegen_ext.DISABLED = was
    res.update(dim=dim, missing_tensor=mt, missing_scalar=ms, baseline_missing=bt + bs, compiles=False,
               matches_pymc=False, matches_reference=None)
    if mt or ms:
        return res
    sym = res["symbol"]
    try:
        t = time.perf_counter()
        so, data, dim2, _ = compile_model_capi(model, sym)
        res["build_s"] = time.perf_counter() - t
    except Exception as e:     # codegen gap not visible to missing_ops  # noqa: BLE001 - record individual failures and continue the survey
        res["compile_error"] = f"{type(e).__name__}: {e}"[:400]
        return res
    res["compiles"] = True
    res["pymc_check"] = check_vs_pymc(model, so, sym, data, dim2, rtol=port.rtol, ref_mode=port.ref_mode)
    res["matches_pymc"] = res["pymc_check"]["match"]
    if not (do_sample and res["matches_pymc"]):
        return res
    # per-evaluation logp + gradient cost (explains the speedups): Mojo kernel via the Rust
    # driver's --bench-evals, numba via PyTensor's jit_fn from Python (Phase 2 methodology)
    sys.path.insert(0, str(ROOT / "bench"))
    from phase2_nuts import mojo_kernel_us, numba_kernel_us
    res["kernel_us"] = {"mojo": mojo_kernel_us(so, sym, data), "numba": numba_kernel_us(model)}
    ref = M.load_reference(name)
    ref_summ = _summ(ref)
    try:
        post, st = sample_mojo(model, sym, chains, tune, draws, seed, reps, init=port.init)
        st.update(compare_reference(post, ref_summ))
        res["mojo"] = st
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        res["mojo"] = {"error": f"{type(e).__name__}: {e}"[:400]}
    try:
        post, st = sample_nutpie(model, chains, tune, draws, seed, reps)
        st.update(compare_reference(post, ref_summ))
        res["nutpie"] = st
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        res["nutpie"] = {"error": f"{type(e).__name__}: {e}"[:400]}
    if "sampler_s" in res.get("mojo", {}) and "sampler_s" in res.get("nutpie", {}):
        res["speedup"] = res["nutpie"]["sampler_s"] / res["mojo"]["sampler_s"]
        res["matches_reference"] = bool(res["mojo"]["match"])
    return res


# ------------------------------------------------------------------ tables
def status_of(r):
    if r.get("matches_reference"):
        return "matches-reference"
    if r.get("mojo", {}).get("means_match"):
        return "matches-PyMC (means match reference, R-hat >= 1.05)"
    if r.get("matches_pymc"):
        return "matches-PyMC"
    if r.get("compiles"):
        return "compiles"
    return "unsupported"


def coverage_table(results):
    out = ["| posterior | family | dim | status | missing ops | max z vs ref (Mojo / nutpie) | max R-hat | min ESS bulk | div. (Mojo / nutpie) | kernel us, Mojo / numba | Mojo s | nutpie s | speedup |",
           "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        miss = ", ".join(f"`{o}`" for o in r["missing_tensor"] + r["missing_scalar"]) or "-"
        if r.get("compile_error"):
            miss = "codegen error"
        mj, nu = r.get("mojo", {}), r.get("nutpie", {})
        if "max_z" in mj and "max_z" in nu:
            z = f"{mj['max_z']:.2f} / {nu['max_z']:.2f}"
            rh, ess, dv = f"{mj['max_rhat']:.3f}", f"{mj['min_ess_bulk']:.0f}", f"{mj['divergences']} / {nu['divergences']}"
            ts, tn, sp = f"{mj['sampler_s']:.3f}", f"{nu['sampler_s']:.3f}", f"{r['speedup']:.2f}x"
        else:
            z = rh = ess = dv = ts = tn = sp = "-"
        ku = r.get("kernel_us")
        k = f"{ku['mojo']:.2f} / {ku['numba']:.2f}" if ku else "-"
        out.append(f"| {r['posterior']} | {r['family']} | {r['dim']} | {status_of(r)} | {miss} | {z} | {rh} | {ess} | {dv} | {k} | {ts} | {tn} | {sp} |")
    return "\n".join(out) + "\n"


def _rank(results, key):
    miss = {r["posterior"]: set(key(r)) for r in results}
    blocked = {n: ops for n, ops in miss.items() if ops}
    need, alone = Counter(), Counter()
    for ops in blocked.values():
        need.update(ops)
        if len(ops) == 1:
            alone.update(ops)
    rows = sorted(need, key=lambda o: (-alone[o], -need[o], o))
    out = ["| op | models needing it | models it unblocks alone | posteriors |", "|---|---:|---:|---|"]
    for o in rows:
        names = [n for n, ops in blocked.items() if o in ops]
        out.append(f"| `{o}` | {need[o]} | {alone[o]} | {', '.join(names)} |")
    return "\n".join(out) + "\n"


def ranking(results):
    """Missing ops ranked by how many models each unblocks alone, then by how many need it.

    Two tables: the census before the sweep's new ops (``baseline_missing``) and what is
    still missing now.
    """
    base = _rank(results, lambda r: r.get("baseline_missing", []))
    now = _rank(results, lambda r: r["missing_tensor"] + r["missing_scalar"])
    return ("**Before the sweep's ops** (`ndcodegen_ext` disabled):\n\n" + base
            + "\n**Still missing:**\n\n" + now)


def summary(results):
    n = len(results)
    c = sum(r["compiles"] for r in results)
    p = sum(bool(r["matches_pymc"]) for r in results)
    compared = [r["matches_reference"] for r in results if r.get("matches_reference") is not None]
    sp = [r["speedup"] for r in results if "speedup" in r]
    s = f"{n} posteriors: {c} compile, {p} match PyMC (rtol 1e-10, or a documented port rtol)"
    if compared:
        s += f", {sum(compared)}/{len(compared)} match the reference posterior"
    else:
        s += ", no completed reference comparisons"
    if sp:
        s += f"; speedup vs nutpie median {np.median(sp):.2f}x (min {min(sp):.2f}x, max {max(sp):.2f}x, n={len(sp)})"
    return s


def write_tables(results, out=OUT_JSON):
    # A one-model pilot or a different machine must not replace the published sweep.
    path = pathlib.Path(out).resolve()
    prefix = GEN / "posteriordb" if path == OUT_JSON.resolve() else path.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_name(prefix.name + "_coverage.md").write_text(coverage_table(results))
    prefix.with_name(prefix.name + "_ranking.md").write_text(ranking(results))


def _write_json(path, doc):
    """Keep the last complete checkpoint intact if writing its replacement fails."""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = pathlib.Path(directory) / path.name
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(path)


def _completed(path, meta, names):
    """Keep finished measurements, including legitimate reference mismatches."""
    doc = json.loads(path.read_text())
    if doc.get("meta") != meta:
        raise ValueError(f"{path} has incompatible sweep metadata. Choose a different --out.")
    rows = doc["results"]
    saved = {r["posterior"]: r for r in rows}
    if len(saved) != len(rows):
        raise ValueError(f"{path} contains duplicate posterior records")
    if not saved.keys() <= set(names):
        raise ValueError(f"{path} contains other posteriors. Use the original --models or --merge.")
    completed = {}
    for name, row in saved.items():
        if (row.get("error") or row.get("compile_error") or not row.get("compiles")
                or not row.get("matches_pymc") or not row.get("pymc_check", {}).get("match")):
            continue
        if meta["sampled"]:
            if row.get("matches_reference") is None or "speedup" not in row:
                continue
            stats = [row.get(side, {}) for side in ("mojo", "nutpie")]
            if any("sampler_s" not in s or "error" in s or len(s.get("sampler_s_runs", [])) != meta["reps"]
                   for s in stats):
                continue
        completed[name] = row
    return completed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="clone posteriordb into .cache/posteriordb and exit")
    ap.add_argument("--models", default="", help="comma-separated posterior names (default: all)")
    ap.add_argument("--no-sample", action="store_true")
    mode.add_argument("--tables-only", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3, help="timing runs per sampler (median reported)")
    ap.add_argument("--out", default=str(OUT_JSON))
    mode.add_argument("--merge", action="store_true",
                      help="replace the --models entries in the existing JSON, keeping the other rows and metadata")
    mode.add_argument("--resume", action="store_true",
                      help="reuse completed results in --out when the host and sweep settings match")
    a = ap.parse_args()
    if a.fetch:
        fetch(ROOT / ".cache" / "posteriordb")
        return
    if a.reps < 1:
        ap.error("--reps must be positive")
    path = pathlib.Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        doc = json.loads(path.read_text())
        results = doc["results"]
        for r in results:      # re-apply the current match rule to the stored statistics
            for side in ("mojo", "nutpie"):
                if "max_z" in r.get(side, {}):
                    set_match(r[side])
            if "max_z" in r.get("mojo", {}):
                r["matches_reference"] = r["mojo"]["match"]
        doc["meta"]["rhat_tol"] = RHAT_TOL
        _write_json(path, doc)
        write_tables(results, a.out)
        print(summary(results))
        return
    from nuts_bench.runners import cpu_name
    meta = {"source": benchmark_source.snapshot(), "cpu": cpu_name(), "platform": sys.platform, "data_revision": PINNED_SHA,
                "chains": 4, "tune": 1000, "draws": 1000, "seed": a.seed, "z_tol": Z_TOL, "rhat_tol": RHAT_TOL, "rtol": RTOL, "n_points": 20,
                "reps": a.reps, "timing": "sampler only, median of reps: mojo-nuts sample_seconds vs nutpie.sample(return_raw_trace=True) wall time",
                "sampled": not a.no_sample}
    names = a.models.split(",") if a.models else list(M.MODELS)
    if len(names) != len(set(names)) or set(names) - M.MODELS.keys():
        ap.error("--models must list unique names from the reference-backed sweep")
    if a.merge:
        doc = json.loads(path.read_text())
        # An explicit no-sample replacement can invalidate old timing rows.
        # Never attach a new run to an older implementation's measurements.
        expected = dict(meta, sampled=doc.get("meta", {}).get("sampled"))
        if doc.get("meta") != expected or (meta["sampled"] and not expected["sampled"]):
            raise ValueError(f"{path} has incompatible source or settings. Choose a different --out.")
    rows = _completed(path, meta, names) if a.resume and path.exists() else {}
    missing = [n for n in names if n not in rows and not M.available(n)]
    if missing:
        raise SystemExit(f"posteriordb data not found for {missing}; run with --fetch first")
    for n in names:
        if n in rows:
            print(f"{n}: reusing completed measurement", flush=True)
            continue
        load = os.getloadavg()[0]
        t = time.perf_counter()
        try:
            r = run_one(n, do_sample=not a.no_sample, seed=a.seed, reps=a.reps)
        except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
            traceback.print_exc()
            r = {"posterior": n, "family": M.MODELS[n].family, "dim": 0, "missing_tensor": [], "missing_scalar": [],
                     "compiles": False, "matches_pymc": False, "error": f"{type(e).__name__}: {e}"[:400]}
        r["sweep_s"] = time.perf_counter() - t
        r.update(load_before=load, load_after=os.getloadavg()[0])
        benchmark_source.require_unchanged(meta["source"])
        rows[n] = r
        if not a.merge:
            _write_json(path, {"meta": meta, "results": [rows[k] for k in names if k in rows]})
        print(f"{n}: {status_of(r)} {r.get('missing_tensor', [])} {r.get('missing_scalar', [])} "
              f"{r.get('compile_error', '')} speedup={r.get('speedup', '-')} ({r['sweep_s']:.1f}s)", flush=True)
    if a.merge:
        results = [rows.pop(r["posterior"], r) for r in doc["results"]] + list(rows.values())
        doc["results"] = results
        _write_json(path, doc)
    else:
        results = [rows[k] for k in names]
    write_tables(results, a.out)
    print(summary(results))


if __name__ == "__main__":
    main()
