"""Sampler interception for the gallery harness (runs inside the notebook kernel).

``install(config)`` patches ``pm.sample``, ``pm.sample_smc``, ``pm.fit`` and
``nutpie.sample`` before the notebook's first cell. On each ``pm.sample`` call it:

1. records the model, the sampler kwargs and the call site (notebook cell);
2. classifies the call: tier C when PyMC would not use NUTS for every variable (an explicit
   non-NUTS ``step``, discrete variables, BART), else tier B when ``missing_ops`` is not empty
   or the codegen fails, else tier A;
3. for tier A, checks the generated logp / dlogp against PyMC at rtol 1e-10 on 20 points;
4. runs every selected backend with the notebook's chains / tune / draws / target_accept:
   ``pymc`` (default NUTS), ``mojo`` (``pytensor_mojo.sample``), ``nutpie`` (numba),
   ``numpyro`` and ``blackjax``; each one's posterior is compared with the ``pymc`` one;
5. writes one JSON line per (notebook, call, backend, rep) and hands back the trace of the
   sampler the notebook asked for (PyMC default NUTS unless it set ``nuts_sampler``), so the
   rest of the notebook runs unchanged.

``pm.sample_smc``, ``pm.fit`` and a direct ``nutpie.sample`` are recorded and run as the
notebook wrote them; no other backend re-runs them. Where they carry a ``pm.Model`` its
kernel is still classified and checked.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import resource
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(ROOT / "bench" / "posteriordb"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

ALL_BACKENDS = ("pymc", "mojo", "nutpie", "numpyro", "blackjax")
RTOL = 1e-10
Z_TOL = 4.5          # posterior means: within 4.5 combined MCSEs of PyMC default NUTS
SD_TOL = 0.20        # posterior sds: within 20 %
RHAT_TOL = 1.01
SUMMARY_CAP = 2000   # max elements stored per backend summary (for the published comparison)

STATE: dict = {}     # set by install()


# ====================================================================== records
def _mb(x):
    # ru_maxrss is bytes on macOS, kilobytes on Linux
    return x / 2**20 if sys.platform == "darwin" else x / 2**10


def _rss():
    return {"peak_rss_mb": round(_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), 1),
                "peak_rss_children_mb": round(_mb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss), 1)}


def fingerprint() -> dict:
    """Machine and environment, without host names, user names or paths."""
    import importlib.metadata as md

    from bench import benchmark_source
    from pytensor_mojo._paths import find_sampler

    try:
        sampler = find_sampler()
    except FileNotFoundError:
        sampler = None
    source = benchmark_source.snapshot(
        ROOT, extra_patterns=("bench/gallery/*.py", "bench/gallery/*.mojo", "bench/gallery_census.jsonl"), sampler=sampler
    )
    vers = {}
    for p in ("pymc", "pytensor", "numpy", "nutpie", "numpyro", "jax", "blackjax", "arviz", "pymc-bart", "bambi"):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    cpu = platform.processor()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=False, capture_output=True, text=True,
                                 timeout=5).stdout.strip() or cpu
        except (OSError, subprocess.SubprocessError):
            cpu = platform.processor()
    os_ver = platform.release()
    if sys.platform == "darwin":
        os_ver = "macOS " + (platform.mac_ver()[0] or os_ver)
    # chip model and OS version only: records are published per notebook
    fp = {"os": platform.system(), "os_version": os_ver, "machine": platform.machine(), "cpu": cpu,
              "ncpu": os.cpu_count(), "python": platform.python_version(), "packages": vers,
              "repo_sha": source["revision"], "source": source}
    fp["id"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:12]
    return fp


def emit(rec: dict):
    """Append one JSON line to the run's record file (and keep it in memory)."""
    rec = dict(rec)
    rec.setdefault("notebook", STATE.get("notebook"))
    rec.setdefault("env_id", STATE.get("env", {}).get("id"))
    rec.setdefault("rep", STATE.get("rep", 0))
    STATE.setdefault("records", []).append(rec)
    out = STATE.get("out")
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")
    return rec


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return repr(o)


def _err(e) -> dict:
    return {"error_class": type(e).__name__, "error": f"{type(e).__name__}: {e}"[:500]}


def current_cell():
    """Notebook cell index of the running cell (see ``cell_map`` in the config)."""
    if STATE.get("cell") is not None:
        return STATE["cell"]
    # k-th cell run after the setup cell (counted by the pre_run_cell hook) -> cell_map[k]
    k = STATE.get("exec_k")
    m = STATE.get("cell_map") or []
    return m[k] if k is not None and 0 < k < len(m) else None


def set_cell(i):
    STATE["cell"] = i


# ====================================================================== kwargs and models
def _resolve_sample_kwargs(args, kwargs) -> dict:
    import pymc as pm
    kw = dict(kwargs)
    if args:
        kw["draws"] = args[0]
    draws = int(kw.get("draws", 1000))
    tune = kw.get("tune")
    tune = 1000 if tune is None else int(tune)
    chains = kw.get("chains")
    cores = kw.get("cores")
    if cores is None:
        cores = min(4, os.cpu_count() or 1)
    if chains is None:
        chains = max(2, int(cores))
    ns_kw = kw.get("nuts_sampler_kwargs") or {}
    ta = kw.get("target_accept", ns_kw.get("target_accept"))
    if ta is None and isinstance(kw.get("nuts"), dict):
        ta = kw["nuts"].get("target_accept")
    step = kw.get("step")
    seed = kw.get("random_seed")
    return {"draws": draws, "tune": tune, "chains": int(chains), "cores": int(cores), "target_accept": float(ta or 0.8),
                "target_accept_set": ta is not None, "nuts_sampler": kw.get("nuts_sampler") or "pymc",
                "init": kw.get("init", "auto"), "step": None if step is None else _step_name(step),
                "random_seed": seed if isinstance(seed, (int, np.integer)) or seed is None else type(seed).__name__,
                "return_inferencedata": kw.get("return_inferencedata", True),
                "model": pm.modelcontext(kw.get("model")) if kw.get("model") is not None else None}


def _step_name(step):
    if isinstance(step, (list, tuple)):
        return [_step_name(s) for s in step]
    return type(step).__name__


def _model(kw):
    import pymc as pm
    return pm.modelcontext(kw.get("model"))


def _model_info(model) -> dict:
    return {"name": model.name or None, "free_rvs": [v.name for v in model.free_RVs],
                "n_observed": len(model.observed_RVs), "n_deterministics": len(model.deterministics),
                "n_potentials": len(model.potentials),
                "value_shapes": {v.name: list(v.type.shape) for v in model.value_vars}}


def nuts_eligible(model, step) -> tuple[bool, str]:
    """Would ``pm.sample`` use NUTS for every variable? (``assign_step_methods`` does not compile.)"""
    from pymc.sampling.mcmc import assign_step_methods
    from pymc.step_methods import NUTS
    if step is not None:
        steps = step if isinstance(step, (list, tuple)) else [step]
        names = {type(s).__name__ for s in steps}
        if names != {"NUTS"}:
            return False, f"explicit step: {sorted(names)}"
    try:
        _, sel = assign_step_methods(model, None)
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        return False, f"assign_step_methods failed: {type(e).__name__}"
    other = {k.__name__: [v.name for v in vs] for k, vs in sel.items() if k is not NUTS}
    if step is None and other:
        return False, "non-NUTS steps: " + ", ".join(f"{k}({len(v)})" for k, v in other.items())
    if not model.value_vars:
        return False, "no free variables"
    return True, ""


def frozen(model):
    """The model with dims and ``pm.Data`` frozen to constants (the backend needs static shapes)."""
    from pymc.model.transform.optimization import freeze_dims_and_data
    return freeze_dims_and_data(model)


def _symbol(call_id=None):
    """One symbol prefix per notebook, not per call.

    ``build_library`` caches each library by a sha256 of its generated source, and the
    symbol is part of that source. With a per-notebook symbol, calls whose models have the
    same structure (a notebook looping over priors or data subsets) generate the same source
    and reuse one library; their data goes in the separate data buffer.
    """
    nb = re.sub(r"[^a-z0-9]", "", (STATE.get("notebook") or "nb").lower())[:20]
    return f"gal_{nb}"


def _libs(sym):
    from pytensor_mojo._paths import lib_name
    from pytensor_mojo.ndcodegen import CACHE
    return set(CACHE.glob(lib_name(f"{sym}_*")))


def codegen_reason(e) -> str:
    """A short, path-free label for a codegen failure, so the ranking can group them.

    For a failed ``mojo build`` it is the first compiler ``error:`` line; otherwise the
    exception type and the start of its message.
    """
    msg = str(e)
    if "mojo build failed" in msg:
        for ln in msg.splitlines():
            if "error:" in ln:
                txt = ln.split("error:", 1)[1].strip()
                return "mojo build: " + re.sub(r"'[^']*'", "'*'", txt)[:80]
        return "mojo build"
    first = msg.splitlines()[0] if msg else ""
    return f"{type(e).__name__} {first}"[:80].strip()


def classify_and_compile(model, call_id) -> dict:
    """missing_ops, then compile and check logp / dlogp vs PyMC. Tier A, B or C (set by caller)."""
    import sweep  # bench/posteriordb/sweep.py: optimized_graph, check_vs_pymc

    from pytensor_mojo.ndcodegen import missing_ops
    from pytensor_mojo.ndlinker import compile_model_capi
    res = {"tier": None, "missing_ops": [], "compiled": False}
    try:
        fm = frozen(model)
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        res.update(tier="B", missing_ops=["freeze_dims_and_data"], **_err(e))
        return res
    res["_frozen"] = fm
    try:
        fg, dim = sweep.optimized_graph(fm)
    except NotImplementedError as e:          # dynamic value-var shapes
        res.update(tier="B", missing_ops=["static-shape"], **_err(e))
        return res
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        res.update(tier="B", missing_ops=["graph-build"], **_err(e))
        return res
    mt, ms = missing_ops(fg)
    res.update(dim=dim, missing_ops=mt + ms)
    if mt or ms:
        res["tier"] = "B"
        return res
    sym = _symbol(call_id)
    try:
        before = _libs(sym)
        t = time.perf_counter()
        so, data, dim2, _ = compile_model_capi(fm, sym)
        res["compile_s"] = time.perf_counter() - t
        res["lib_cache_hit"] = so in before
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        res.update(tier="B", missing_ops=[f"codegen-error: {codegen_reason(e)}"], **_err(e))
        return res
    res.update(tier="A", compiled=True, symbol=sym)
    try:
        chk = sweep.check_vs_pymc(fm, so, sym, data, dim2, rtol=RTOL)
    except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
        chk = dict(match=False, **_err(e))
    res["logp_check"] = chk
    return res


# ====================================================================== posteriors
def posterior_arrays(trace, names) -> dict:
    """{name: (chain, draw, ...)} from a DataTree / InferenceData / MultiTrace."""
    out = {}
    if hasattr(trace, "get_values") and not hasattr(trace, "posterior"):   # MultiTrace
        for n in names:
            if n in trace.varnames:
                out[n] = np.stack([np.asarray(c) for c in trace.get_values(n, combine=False)])
        return out
    post = trace["posterior"] if not hasattr(trace, "posterior") else trace.posterior
    for n in names:
        if n in post:
            out[n] = np.asarray(post[n].values, dtype=float)
    return out


def _flat(post):
    return {n: a.reshape(a.shape[0], a.shape[1], -1) for n, a in post.items()}


def element_stats(post) -> dict:
    import arviz_stats as azs
    st = {}
    for n, a in _flat(post).items():
        st[n] = {"mean": a.mean(axis=(0, 1)), "sd": a.std(axis=(0, 1), ddof=1),
                     "mcse": np.atleast_1d(azs.mcse(a)), "mcse_sd": np.atleast_1d(azs.mcse(a, method="sd")),
                     "ess_bulk": np.atleast_1d(azs.ess(a, method="bulk")),
                     "ess_tail": np.atleast_1d(azs.ess(a, method="tail", prob=(0.05, 0.95))),
                     "rhat": np.atleast_1d(azs.rhat(a)) if a.shape[0] > 1 else np.full(a.shape[2], np.nan)}
    return st


def diag_summary(st) -> dict:
    def agg(key, fn):
        v = np.concatenate([s[key] for s in st.values()]) if st else np.array([])
        v = v[np.isfinite(v)]
        return float(fn(v)) if v.size else None
    return {"ess_bulk_min": agg("ess_bulk", np.min), "ess_tail_min": agg("ess_tail", np.min),
                "rhat_max": agg("rhat", np.max), "n_elements": int(sum(s["mean"].size for s in st.values()))}


def compare_posteriors(st, ref) -> dict:
    """Means within Z_TOL combined MCSEs and sds within SD_TOL of the reference (PyMC default)."""
    worst_z = worst_sd = worst_zsd = 0.0
    wz = wsd = None
    n = 0
    for name, s in st.items():
        r = ref.get(name)
        if r is None or r["mean"].shape != s["mean"].shape:
            continue
        den = np.hypot(s["mcse"], r["mcse"])
        z = np.where(den > 0, np.abs(s["mean"] - r["mean"]) / np.where(den > 0, den, 1), 0.0)
        sd = np.where(r["sd"] > 0, np.abs(s["sd"] / np.where(r["sd"] > 0, r["sd"], 1) - 1), 0.0)
        # advisory alternative to the 20 % rule: sds within Z_TOL combined MCSE(sd)
        dsd = np.hypot(s["mcse_sd"], r["mcse_sd"])
        zsd = np.where(dsd > 0, np.abs(s["sd"] - r["sd"]) / np.where(dsd > 0, dsd, 1), 0.0)
        worst_zsd = max(worst_zsd, float(np.nanmax(zsd)) if zsd.size else 0.0)
        n += z.size
        if z.size and np.nanmax(z) > worst_z:
            worst_z, wz = float(np.nanmax(z)), f"{name}[{int(np.nanargmax(z))}]"
        if sd.size and np.nanmax(sd) > worst_sd:
            worst_sd, wsd = float(np.nanmax(sd)), f"{name}[{int(np.nanargmax(sd))}]"
    rh = diag_summary(st)["rhat_max"]
    means_ok = n > 0 and worst_z < Z_TOL
    sds_ok = n > 0 and worst_sd < SD_TOL
    rhat_ok = rh is None or rh < RHAT_TOL
    return {"n_compared": n, "max_z": worst_z, "worst_z": wz, "max_sd_rel": worst_sd, "worst_sd": wsd, "rhat_max": rh,
                "max_z_sd": worst_zsd, "sds_match_mcse": bool(n > 0 and worst_zsd < Z_TOL),
                "means_match": bool(means_ok), "sds_match": bool(sds_ok), "rhat_ok": bool(rhat_ok),
                "match": bool(means_ok and sds_ok and rhat_ok),
                # the Phase 2 gate: sds within Z_TOL combined MCSE(sd) instead of 20 %
                "match_mcse": bool(means_ok and n > 0 and worst_zsd < Z_TOL and rhat_ok)}


def _labels(model, name, shape):
    """ArviZ-style element labels, ``x[coord, coord]``, in C order."""
    if not shape:
        return [name]
    dims = (model.named_vars_to_dims or {}).get(name) or ()
    axes = []
    for k, n in enumerate(shape):
        d = dims[k] if k < len(dims) else None
        c = model.coords.get(d) if d else None
        axes.append([str(x) for x in c] if c is not None and len(c) == n else [str(i) for i in range(n)])
    out = [[]]
    for ax in axes:
        out = [o + [a] for o in out for a in ax]
    return [f"{name}[{', '.join(o)}]" for o in out]


def labelled_summary(model, post, st) -> dict:
    out = {}
    for n, s in st.items():
        labs = _labels(model, n, post[n].shape[2:])
        for i, lab in enumerate(labs[:SUMMARY_CAP - len(out)]):
            out[lab] = {"mean": float(s["mean"][i]), "sd": float(s["sd"][i]), "mcse_mean": float(s["mcse"][i])}
        if len(out) >= SUMMARY_CAP:
            break
    return out


def _sample_stats(trace, key):
    try:
        ss = trace["sample_stats"] if not hasattr(trace, "sample_stats") else trace.sample_stats
        return np.asarray(ss[key].values) if key in ss else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


# ====================================================================== backends
def _run_pymc_like(orig, args, kwargs, nuts_sampler, seed=None):
    kw = dict(kwargs)
    kw["nuts_sampler"] = nuts_sampler
    kw["progressbar"] = False
    if seed is not None:
        kw["random_seed"] = seed
    if nuts_sampler != "pymc":
        kw.pop("step", None)
        kw.pop("init", None)
        kw.pop("trace", None)
    t = time.perf_counter()
    tr = orig(*args, **kw)
    wall = time.perf_counter() - t
    attrs = tr["posterior"].attrs if hasattr(tr, "__getitem__") and not hasattr(tr, "get_values") else {}
    st = attrs.get("sampling_time")
    sample_s = float(st) if st is not None else wall
    return tr, {"wall_s": wall, "sample_s": sample_s, "compile_s": max(0.0, wall - sample_s),
                    "timing_note": "sampling_time attr" if st is not None else "wall"}


def _run_mojo(model_frozen, sym, rk, seed):
    from pytensor_mojo.sample import sample
    t = time.perf_counter()
    tr = sample(model_frozen, chains=rk["chains"], cores=rk["cores"], tune=rk["tune"], draws=rk["draws"], seed=seed,
                target_accept=rk["target_accept"], name=sym)
    wall = time.perf_counter() - t
    sample_s = float(tr.attrs["sampling_time"])
    return tr, {"wall_s": wall, "sample_s": sample_s, "compile_s": max(0.0, wall - sample_s),
                    "timing_note": "mojo-nuts sample_seconds"}


def _run_nutpie(model_frozen, rk, seed):
    import nutpie
    t = time.perf_counter()
    cm = nutpie.compile_pymc_model(model_frozen, backend="numba")
    compile_s = time.perf_counter() - t
    t = time.perf_counter()
    tr = ORIG["nutpie.sample"](cm, chains=rk["chains"], tune=rk["tune"], draws=rk["draws"], seed=seed,
                               cores=rk["cores"], target_accept=rk["target_accept"], progress_bar=False)
    s = time.perf_counter() - t
    return tr, {"wall_s": compile_s + s, "compile_s": compile_s, "sample_s": s, "timing_note": "nutpie.sample wall"}


def _backend_record(base, backend, trace, timing, model, free, ref_stats, keep_summary, nutpie_stats=None):
    rec = dict(base, backend=backend, status="ok", **timing)
    post = posterior_arrays(trace, free)
    st = element_stats(post)
    rec.update(diag_summary(st))
    div = _sample_stats(trace, "diverging")
    rec["divergences"] = int(div.sum()) if div is not None else None
    ns = _sample_stats(trace, "n_steps")
    rec["grad_evals"] = int(ns.sum()) if ns is not None else None
    if rec.get("ess_bulk_min") and rec.get("sample_s"):
        rec["ess_bulk_per_s"] = rec["ess_bulk_min"] / rec["sample_s"]
    if ref_stats is not None and backend != "pymc":
        rec["posterior_check"] = compare_posteriors(st, ref_stats)
    if nutpie_stats is not None and backend not in ("pymc", "nutpie"):
        # second reference: nutpie runs the same nuts-rs sampler as ours
        rec["posterior_check_nutpie"] = compare_posteriors(st, nutpie_stats)
    if keep_summary:
        # free variables plus deterministics: published tables often report derived quantities
        dets = [d.name for d in model.deterministics]
        dpost = {k: v for k, v in posterior_arrays(trace, dets).items() if v[0, 0].size <= SUMMARY_CAP}
        both = dict(post, **dpost)
        rec["summary"] = labelled_summary(model, both, dict(st, **element_stats(dpost)))
    return rec, st


# ====================================================================== patched entry points
ORIG: dict = {}


def _base(kind, kw_resolved, model, extra=None):
    STATE["call"] = STATE.get("call", -1) + 1
    load = os.getloadavg()
    base = {"type": "call", "kind": kind, "call": STATE["call"], "cell": current_cell(),
                "kwargs": {k: v for k, v in kw_resolved.items() if k != "model"},
                "model": _model_info(model) if model is not None else None, "loadavg_before": list(load)}
    if extra:
        base.update(extra)
    return base


def patched_sample(*args, **kwargs):
    if STATE.get("busy"):                       # a backend calling pm.sample: pass through
        return ORIG["pm.sample"](*args, **kwargs)
    STATE["busy"] = True
    try:
        return _intercept_sample(args, kwargs)
    finally:
        STATE["busy"] = False


def _intercept_sample(args, kwargs):
    orig = ORIG["pm.sample"]
    model = _model(kwargs)
    rk = _resolve_sample_kwargs(args, kwargs)
    base = _base("pm.sample", rk, model)
    t0 = time.perf_counter()
    ok, why = nuts_eligible(model, kwargs.get("step"))
    backends = list(STATE.get("backends", ALL_BACKENDS))
    want = rk["nuts_sampler"]
    rep = STATE.get("rep", 0)
    seed = 100 + rep
    if not ok:
        # tier C: run as written, recorded, nothing else re-runs it
        cls = classify_and_compile(model, base["call"]) if STATE.get("check_c_kernels", True) else {}
        cls.pop("_frozen", None)
        base.update(tier="C", reason=why, missing_ops=cls.get("missing_ops", []), kernel_tier=cls.get("tier"),
                    logp_check=cls.get("logp_check"))
        try:
            tr, timing = _run_pymc_like(orig, args, kwargs, want)
            rec, _ = _backend_record(base, "notebook", tr, timing, model, [v.name for v in model.free_RVs], None,
                                     STATE.get("keep_summary", True))
            rec.update(_rss(), loadavg_after=list(os.getloadavg()))
            emit(rec)
            for b in backends:
                if b != "pymc":
                    emit(dict(base, backend=b, status="na", reason="not a gradient-sampler workload: " + why))
            return tr
        except Exception as e:
            emit(dict(base, backend="notebook", status="error", **_err(e), traceback=traceback.format_exc()[-2000:]))
            raise
    cls = classify_and_compile(model, base["call"])
    fm = cls.pop("_frozen", None)
    base.update(tier=cls["tier"], missing_ops=cls["missing_ops"], dim=cls.get("dim"),
                logp_check=cls.get("logp_check"), mojo_compile_s=cls.get("compile_s"),
                lib_cache_hit=cls.get("lib_cache_hit"))
    if "error" in cls:
        base["classify_error"] = cls["error"]
    reps = STATE.get("timing_reps")
    if reps and cls["tier"] == "A":
        import timing
        first = None
        for setting, index, pos, kw in timing.rounds(args, kwargs, reps, STATE.get("as_written_only")):
            params = _resolve_sample_kwargs(pos, kw)
            meta = dict(base, setting=setting, rep=index, timing_reps=reps,
                        kwargs={k: v for k, v in params.items() if k != "model"})
            trace = _compare(pos, kw, params, model, fm, meta, cls, backends, 100 + index)
            if first is None:
                first = trace
        STATE.setdefault("call_wall", []).append(time.perf_counter() - t0)
        return first
    trace = _compare(args, kwargs, rk, model, fm, base, cls, backends, seed)
    STATE.setdefault("call_wall", []).append(time.perf_counter() - t0)
    return trace


def _compare(args, kwargs, rk, model, fm, base, cls, backends, seed):
    orig = ORIG["pm.sample"]
    want = rk["nuts_sampler"]
    free = [v.name for v in model.free_RVs]
    keep = STATE.get("keep_summary", True) and "setting" not in base
    handed, ref_stats, nutpie_stats = None, None, None
    # PyMC first (the reference), then nutpie (the second reference), then the rest
    order = ["pymc"] + (["nutpie"] if "nutpie" in backends else []) + [b for b in backends
                                                                      if b not in ("pymc", "nutpie")]
    for b in order:
        if "setting" in base:
            base = dict(base, loadavg_before=list(os.getloadavg()))
        if b not in backends and b != want and b != "pymc":
            continue
        if b in STATE.get("disabled", {}):
            emit(dict(base, backend=b, status="skipped", reason=STATE["disabled"][b]))
            continue
        if b == "mojo" and cls["tier"] != "A":
            emit(dict(base, backend=b, status="na", reason=f"tier {cls['tier']}: {cls['missing_ops']}"))
            continue
        if b == "mojo" and STATE.get("require_logp_match", True) and not (cls.get("logp_check") or {}).get("match"):
            emit(dict(base, backend=b, status="blocked", reason="logp/dlogp check failed"))
            continue
        try:
            if b == "pymc":
                tr, timing = _run_pymc_like(orig, args, kwargs, "pymc")
            elif b in ("numpyro", "blackjax"):
                tr, timing = _run_pymc_like(orig, args, kwargs, b, seed=None if b == want else seed)
            elif b == "nutpie":
                tr, timing = _run_nutpie(fm if fm is not None else model, rk, seed)
            elif b == "mojo":
                rk_m = dict(rk, chains=int(STATE.get("mojo_chains") or rk["chains"]))
                tr, timing = _run_mojo(fm, cls["symbol"], rk_m, seed)
            else:
                continue
            rec, st = _backend_record(base, b, tr, timing, model, free, ref_stats, keep, nutpie_stats)
            if b == "mojo" and STATE.get("mojo_chains"):
                rec["chains_run"] = int(STATE["mojo_chains"])
            if b == "pymc":
                ref_stats = st
            elif b == "nutpie":
                nutpie_stats = st
            rec.update(_rss(), loadavg_after=list(os.getloadavg()))
            if "setting" in base:
                from timing import throttled
                rec["throttled"] = throttled()
            emit(rec)
            if b == want or (b == "pymc" and handed is None):
                handed = (b, tr)
        except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
            emit(dict(base, backend=b, status="error", **_err(e), traceback=traceback.format_exc()[-2000:]))
            if b == "blackjax":
                # PyMC 6.4 + BlackJAX 1.7.1 fail on every model (progress_bar keyword, then a
                # squeeze error); one failure disables it for the rest of the notebook
                STATE.setdefault("disabled", {})["blackjax"] = "disabled after: " + str(e)[:200]
    if handed is None:
        # the baseline itself failed: re-raise from the notebook's own call so the error is upstream's
        return orig(*args, **kwargs)
    STATE["handed"] = handed[0]
    return handed[1]


def _passthrough(kind, key):
    def wrapper(*args, **kwargs):
        if STATE.get("busy"):
            return ORIG[key](*args, **kwargs)
        STATE["busy"] = True
        try:
            model = None
            try:
                import pymc as pm
                model = pm.modelcontext(kwargs.get("model")) if kind != "nutpie.sample" else None
            except (ImportError, TypeError):
                model = None
            rk = {k: v for k, v in kwargs.items() if isinstance(v, (int, float, str, bool, type(None)))}
            if kind == "pm.fit" and args:
                rk["n"] = args[0]
            base = _base(kind, rk, model)
            base.update(tier="C", reason=f"{kind}: recorded, not re-run")
            if model is not None and STATE.get("check_c_kernels", True):
                try:
                    cls = classify_and_compile(model, base["call"])
                    cls.pop("_frozen", None)
                    base.update(kernel_tier=cls.get("tier"), missing_ops=cls.get("missing_ops"),
                                logp_check=cls.get("logp_check"))
                except Exception as e:  # noqa: BLE001 - record individual failures and continue the survey
                    base.update(kernel_tier=None, classify_error=_err(e)["error"])
            t = time.perf_counter()
            try:
                out = ORIG[key](*args, **kwargs)
            except Exception as e:
                emit(dict(base, backend="notebook", status="error", **_err(e)))
                raise
            emit(dict(base, backend="notebook", status="ok", wall_s=time.perf_counter() - t, **_rss()))
            return out
        finally:
            STATE["busy"] = False
    return wrapper


# ====================================================================== install
def install(config: dict):
    """Patch the samplers and the data loaders. ``config`` keys:

    ``notebook`` (id), ``out`` (JSONL path), ``backends``, ``rep``, ``cell_map`` (execution
    count -> notebook cell index), ``data_cache`` / ``examples_root`` / ``pinned_sha`` /
    ``offline`` (see ``datacache``), ``keep_summary``, ``check_c_kernels``, ``plain``,
    ``mojo_chains`` (chains for the Mojo run, default the notebook's).
    """
    import pymc as pm
    from pymc.sampling import mcmc
    STATE.clear()
    STATE.update(config)
    STATE["env"] = fingerprint()
    STATE["backends"] = [b for b in config.get("backends", ALL_BACKENDS) if _available(b)]
    try:
        ip = get_ipython()
    except NameError:
        ip = None
    if ip is not None:
        def _count(info=None):
            STATE["exec_k"] = STATE.get("exec_k", 0) + 1
        ip.events.register("pre_run_cell", _count)
    if not config.get("plain"):
        # "plain" runs (confirming an upstream failure) patch only the data loaders
        if not ORIG:
            ORIG["pm.sample"] = pm.sample
            ORIG["pm.sample_smc"] = pm.sample_smc
            ORIG["pm.fit"] = pm.fit
        sample = functools.wraps(ORIG["pm.sample"])(patched_sample)
        pm.sample = sample
        mcmc.sample = sample
        pm.sample_smc = functools.wraps(ORIG["pm.sample_smc"])(_passthrough("pm.sample_smc", "pm.sample_smc"))
        pm.fit = functools.wraps(ORIG["pm.fit"])(_passthrough("pm.fit", "pm.fit"))
        try:
            from pymc import smc
            smc.sample_smc = pm.sample_smc
            import pymc.variational.inference as vi
            vi.fit = pm.fit
        except (ImportError, AttributeError):
            pass
        try:
            import nutpie
            ORIG.setdefault("nutpie.sample", nutpie.sample)
            nutpie.sample = functools.wraps(ORIG["nutpie.sample"])(_passthrough("nutpie.sample", "nutpie.sample"))
        except ImportError:
            pass
    if config.get("data_cache"):
        import datacache
        cache = datacache.DataCache(config["data_cache"], config.get("examples_root"), config.get("pinned_sha"),
                                    offline=config.get("offline", False),
                                    on_record=lambda r: emit(dict(type="data", **r)))
        STATE["undo_data"] = datacache.install(cache)
    missing = [b for b in config.get("backends", ALL_BACKENDS) if b not in STATE["backends"]]
    emit({"type": "env", "env": STATE["env"], "backends": STATE["backends"], "unavailable_backends": missing})


def _available(b):
    mods = {"pymc": "pymc", "mojo": "pytensor_mojo", "nutpie": "nutpie", "numpyro": "numpyro", "blackjax": "blackjax"}
    import importlib.util
    return importlib.util.find_spec(mods[b]) is not None


def uninstall():
    import pymc as pm
    from pymc.sampling import mcmc
    if ORIG:
        pm.sample = mcmc.sample = ORIG["pm.sample"]
        pm.sample_smc = ORIG["pm.sample_smc"]
        pm.fit = ORIG["pm.fit"]
        if "nutpie.sample" in ORIG:
            import nutpie
            nutpie.sample = ORIG["nutpie.sample"]
    if STATE.get("undo_data"):
        STATE["undo_data"]()
    STATE.clear()


def finite_or_none(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None
