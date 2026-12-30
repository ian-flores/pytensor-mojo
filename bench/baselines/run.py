"""Stan and NumPyro baselines (issue #89): one fit per process, one JSON line per fit.

USAGE
  python bench/baselines/run.py run [--resume] --model hier_regression --sampler stan [--chains 4]
        [--tune 1000] [--draws 10000] [--seed 1] [--reps 5] [--blas-threads 1|default|1,default] [--out FILE]
  python bench/baselines/run.py tables [--protocol five|eight] [--out FILE]

run
    For each repetition, start a new Python process that builds the model, compiles it and
    samples it, and append one JSON line to ``--out`` (default bench/baselines/results.jsonl).
    With ``--resume``, skip completed seeds for matching workloads on this machine.
    Every process gets empty compile caches (PyTensor's C modules, Numba, Mojo libraries,
    the Stan executable), so compile time is a first-run time. Repetition i uses seed
    ``--seed + i``. ``--model`` and ``--sampler`` take comma-separated lists.
    ``--blas-threads 1`` (default) sets OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS
    and VECLIB_MAXIMUM_THREADS to 1 in the worker; ``default`` removes them, so the BLAS
    library starts its own threads in every chain (issue #90: MKL on Linux made nutpie 2.5x
    slower). ``1,default`` runs both. Each worker runs in its own process group, and the next
    fit starts only once every process of that group has exited.
tables
    Markdown table per model and sampler: medians over repetitions with min..max ranges, and
    a posterior-agreement check of every sampler against pytensor-mojo. Use --protocol
    five or eight to require the complete paired experiment before producing a table.

Models: see bench/baselines/models.py. Samplers:
  mojo        pytensor_mojo.sample.sample
  nutpie      nutpie, numba backend
  nutpie-jax  nutpie, JAX backend (JAX gradients)
  pymc        pm.sample(nuts_sampler="pymc")
  numpyro     pm.sample(nuts_sampler="numpyro"), chains in parallel on 4 host devices
  stan        CmdStanPy with the hand-written program in bench/baselines/stan/, 4 chains in parallel

Times in each record (seconds):
  compile_s   building the sampler's model code: the C++ build of the Stan program, nutpie's
              compile_pymc_model, and for mojo / pymc the in-process time before sampling
              starts (fit_s - sampling_s). NumPyro's JIT compilation happens inside the
              sampling call, so numpyro has compile_s = fit_s - sampling_s, which is only the
              PyTensor-to-JAX translation, and its sampling_s includes the XLA compile.
  sampling_s  warmup + draws as the sampler reports it: mojo-nuts' own clock, PyMC's
              ``sampling_time`` attribute, nutpie.sample's wall time, and for Stan the slowest
              chain's warmup + sampling time from its CSV (Stan's data loading and CSV
              writing are in sampling_wall_s, the wall time of the CmdStanPy call).
  fit_s       from model object to draws in this process (compile + sample + glue)
  total_s     wall time of the whole process, measured by the parent (imports, data, fit,
              summary statistics)
ESS per second divides the smallest bulk ESS by sampling_s.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

T_START = time.perf_counter()

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import benchmark_source  # noqa: E402

OUT = HERE / "results.jsonl"
SAMPLERS = ["mojo", "nutpie", "nutpie-jax", "pymc", "numpyro", "stan"]
LABELS = {"mojo": "pytensor-mojo", "nutpie": "nutpie (numba)", "nutpie-jax": "nutpie (JAX)", "pymc": "PyMC",
          "numpyro": "NumPyro", "stan": "Stan (CmdStan)"}


# ---------------------------------------------------------------- one fit, in this process
def _fit(sampler, b, chains, tune, draws, seed, workdir):
    """Compile and sample. Returns (posterior dict name -> (chains, draws, ...), divergences,
    times dict)."""
    model = b.model
    names = [rv.name for rv in model.free_RVs]
    t0 = time.perf_counter()
    if sampler == "stan":
        import check_stan
        from cmdstanpy import write_stan_json
        tc = time.perf_counter()
        sm = check_stan.compile_stan(b.stan_file, out_dir=workdir / "stan")
        compile_s = time.perf_counter() - tc
        data = workdir / "data.json"
        write_stan_json(str(data), b.stan_data)
        ts = time.perf_counter()
        fit = sm.sample(data=str(data), chains=chains, parallel_chains=chains, iter_warmup=tune, iter_sampling=draws,
                        seed=seed, show_progress=False, output_dir=str(workdir / "csv"))
        wall = time.perf_counter() - ts
        post = {}
        for n in names:
            a = np.asarray(fit.stan_variable(n))
            post[n] = a.reshape(chains, draws, *a.shape[1:])
        div = int(np.asarray(fit.method_variables()["divergent__"]).sum())
        sampling_s = max(t["warmup"] + t["sampling"] for t in fit.time)
        return post, div, {"compile_s": compile_s, "sampling_s": sampling_s, "sampling_wall_s": wall,
                               "fit_s": time.perf_counter() - t0}
    if sampler in ("nutpie", "nutpie-jax"):
        import nutpie
        tc = time.perf_counter()
        kw = {"backend": "jax", "gradient_backend": "jax"} if sampler == "nutpie-jax" else {"backend": "numba"}
        cm = nutpie.compile_pymc_model(model, **kw)
        compile_s = time.perf_counter() - tc
        ts = time.perf_counter()
        idata = nutpie.sample(cm, chains=chains, tune=tune, draws=draws, seed=seed, cores=chains, progress_bar=False)
        sampling_s = time.perf_counter() - ts
        times = {"compile_s": compile_s, "sampling_s": sampling_s, "sampling_wall_s": sampling_s}
    elif sampler == "mojo":
        from pytensor_mojo.sample import sample
        idata = sample(model, draws, tune=tune, chains=chains, cores=chains, random_seed=seed, progressbar=False,
                       quiet=True, compute_convergence_checks=False)
        times = {"sampling_s": float(idata.attrs["sampling_time"])}
    elif sampler in ("pymc", "numpyro"):
        import pymc as pm
        kw = {"nuts_sampler_kwargs": {"chain_method": "parallel"}} if sampler == "numpyro" else {}
        if sampler == "pymc" and sys.platform == "darwin":
            # PyMC 6.4 forks its chain processes on Apple silicon; a forked child segfaults in
            # Accelerate's BLAS (the X @ beta of the 10k-row regressions). forkserver is safe.
            kw["mp_ctx"] = "forkserver"
        idata = pm.sample(draws, model=model, tune=tune, chains=chains, cores=chains, random_seed=seed,
                          nuts_sampler=sampler, progressbar=False, compute_convergence_checks=False, **kw)
        times = {"sampling_s": float(idata["posterior"].attrs["sampling_time"])}
    else:
        raise ValueError(f"unknown sampler {sampler!r}; choose from {SAMPLERS}")
    times["fit_s"] = time.perf_counter() - t0
    if "compile_s" not in times:
        times["compile_s"] = times["fit_s"] - times["sampling_s"]
        times["sampling_wall_s"] = None
    post = {n: np.asarray(idata["posterior"][n].values) for n in names}
    stats = idata["sample_stats"]
    div = int(np.asarray(stats["diverging"].values).sum()) if "diverging" in stats else None
    return post, div, times


def summarize(post):
    """Per scalar (C-order flattening, ``name[i]`` or ``name[i,j]``): mean, sd, MCSE of the
    mean, bulk ESS, tail ESS (5% and 95% quantiles, as ArviZ), R-hat."""
    import arviz_stats as azs
    rows = {}
    for name, a in post.items():
        a = np.asarray(a, dtype=np.float64)
        shape = a.shape[2:]
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        for j in range(flat.shape[2]):
            x = flat[:, :, j]
            key = name if not shape else f"{name}[{','.join(map(str, np.unravel_index(j, shape)))}]"
            rows[key] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "mcse": float(azs.mcse(x)),
                             "ess_bulk": float(azs.ess(x, method="bulk")),
                             "ess_tail": float(azs.ess(x, method="tail", prob=(0.05, 0.95))), "rhat": float(azs.rhat(x))}
    return rows


def _versions(sampler):
    import importlib.metadata as md
    v = {}
    for p in ("pymc", "pytensor", "numpy", "arviz-stats", "nutpie", "numba", "numpyro", "jax", "jaxlib", "cmdstanpy"):
        try:
            v[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    try:
        v["pytensor-mojo"] = md.version("pytensor-mojo")
    except md.PackageNotFoundError:
        pass
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, cwd=ROOT, capture_output=True, text=True)
    if r.returncode == 0:
        v["pytensor-mojo-git"] = r.stdout.strip()
    if sampler == "mojo":
        r = subprocess.run(["mojo", "--version"], check=False, capture_output=True, text=True)
        if r.returncode == 0:
            v["mojo"] = r.stdout.strip()
    if sampler == "stan":
        import cmdstanpy
        v["cmdstan"] = cmdstanpy.cmdstan_version() and ".".join(map(str, cmdstanpy.cmdstan_version()))
    return v


def machine():
    from nuts_bench.runners import cpu_name
    phys = None
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], check=False, capture_output=True, text=True)
        phys = int(r.stdout) if r.returncode == 0 and r.stdout.strip().isdigit() else None
    return {"cpu": cpu_name(), "cores_logical": os.cpu_count(), "cores_physical": phys, "os": platform.platform(),
                "python": platform.python_version(), "load_1min": round(os.getloadavg()[0], 2)}


BLAS_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def blas_env(base, setting):
    """``base`` with the BLAS thread variables set to 1 (``setting == "1"``) or removed
    (``"default"``: the library picks its own thread count)."""
    env = dict(base)
    for k in BLAS_VARS:
        env.pop(k, None)
        if setting == "1":
            env[k] = "1"
    env["BASELINES_BLAS_THREADS"] = setting
    return env


def blas_info():
    """BLAS libraries loaded in this process (vendor, threads) via threadpoolctl when it is
    installed; else numpy's build-time BLAS name. Called after the fit, so the sampler's
    libraries are loaded."""
    try:
        from threadpoolctl import threadpool_info
        found = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version", "filepath")}
                 for d in threadpool_info()]
        for lib in found:
            if lib["filepath"]:
                lib["filepath"] = pathlib.Path(lib["filepath"]).name
        if found:                       # threadpoolctl does not see Apple's Accelerate
            return found
    except ImportError:
        pass
    try:
        import numpy as np
        cfg = np.show_config(mode="dicts")
        return [{"numpy_blas": cfg["Build Dependencies"]["blas"].get("name")}]
    except Exception:  # noqa: BLE001 - informational only
        return None


def worker(a):
    # XLA sees one CPU device unless told otherwise; NumPyro's parallel chains need one per chain
    os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={a.chains}")
    sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(HERE)]
    import models
    t = time.perf_counter()
    b = models.build(a.model, include_stan_data=a.sampler == "stan", **json.loads(a.size or "{}"))
    data_s = time.perf_counter() - t
    with tempfile.TemporaryDirectory() as d:
        post, div, times = _fit(a.sampler, b, a.chains, a.tune, a.draws, a.seed, pathlib.Path(d))
    s = summarize(post)
    ess_bulk = min(r["ess_bulk"] for r in s.values())
    rec = dict(model=a.model, sampler=a.sampler, size=b.size or None, chains=a.chains, tune=a.tune, draws=a.draws,
               seed=a.seed, dim=len(s), machine=machine(), versions=_versions(a.sampler), data_s=data_s, **times,
               min_ess_bulk=ess_bulk, min_ess_tail=min(r["ess_tail"] for r in s.values()),
               ess_bulk_per_s=ess_bulk / times["sampling_s"], max_rhat=max(r["rhat"] for r in s.values()),
               divergences=div, when=time.strftime("%Y-%m-%dT%H:%M:%S"),
               blas_threads=os.environ.get("BASELINES_BLAS_THREADS", "unknown"),
               blas_env={k: os.environ.get(k) for k in BLAS_VARS}, blas=blas_info(),
               params={k: {f: r[f] for f in ("mean", "sd", "mcse")} for k, r in s.items()})
    print("RESULT " + json.dumps(rec))


# ---------------------------------------------------------------- driver
def cold_env(cache_dir):
    """Every compile cache under ``cache_dir`` (empty: first-run compile times)."""
    sys.path[:0] = [p for p in (str(ROOT / "bench"),) if p not in sys.path]
    from launch_bench import cache_env
    return cache_env(cache_dir)


def wait_group_exit(pgid, wait_s=30.0):
    """Wait until no process of group ``pgid`` is left (the worker has exited and so has
    anything it started), so no thread of one fit runs during the next. Returns how many
    processes were still there when the worker exited (0 normally); after ``wait_s`` the
    rest are killed."""
    def alive():
        r = subprocess.run(["pgrep", "-g", str(pgid)], check=False, capture_output=True, text=True)
        return len(r.stdout.split())
    n = alive()
    t = time.perf_counter()
    while alive() and time.perf_counter() - t < wait_s:
        time.sleep(0.2)
    if alive():
        try:
            os.killpg(pgid, 9)
        except ProcessLookupError:
            pass
    return n


def completed(recs, a, host, source):
    """Do not count partial runs, other datasets or a different host as repetitions."""
    benchmark_source.check(recs, source)
    done = set()
    for r in recs:
        if any(host[k] != r["machine"][k] for k in ("cpu", "cores_logical", "os", "python")):
            raise ValueError("different host or Python version, use a new --out file")
        if (r["chains"], r["tune"], r["draws"]) != (a.chains, a.tune, a.draws):
            raise ValueError("different chain or draw settings, use a new --out file")
        if r["model"] in a.model.split(",") and (r.get("size") or {}) != json.loads(a.size or "{}"):
            raise ValueError("different dataset size, use a new --out file")
        key = (r["model"], r["sampler"], _blas(r), r["seed"])
        if key in done:
            raise ValueError(f"duplicate fit in results: {key}")
        done.add(key)
    return done


def run(a):
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    if a.reps < 1:
        sys.exit("--reps must be positive")
    done = set()
    source = benchmark_source.snapshot()
    if out.exists():
        sys.path.insert(0, str(ROOT))
        prior = completed(load(out), a, machine(), source)
        if a.resume:
            done = prior
    settings = a.blas_threads.split(",")
    if not set(settings) <= {"1", "default"}:
        sys.exit(f"--blas-threads takes 1, default or both (got {a.blas_threads!r})")
    for model in a.model.split(","):
        for rep in range(a.reps):
            for sampler, blas in [(s, b) for s in a.sampler.split(",") for b in settings]:
                seed = a.seed + rep
                if (model, sampler, blas, seed) in done:
                    continue
                cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "worker", "--model", model,
                       "--sampler", sampler, "--chains", str(a.chains), "--tune", str(a.tune), "--draws",
                       str(a.draws), "--seed", str(seed)]
                if a.size:
                    cmd += ["--size", a.size]
                with tempfile.TemporaryDirectory() as d:
                    t = time.perf_counter()
                    # own session: the worker and everything it starts (PyMC's chain processes,
                    # CmdStan) form one process group, checked below before the next fit
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT,
                                         env=blas_env(cold_env(d), blas), start_new_session=True)
                    try:
                        stdout, stderr = p.communicate(timeout=a.timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, 9)
                        stdout, stderr = p.communicate()
                    total = time.perf_counter() - t
                    leftover = wait_group_exit(p.pid)
                r = subprocess.CompletedProcess(cmd, p.returncode, stdout, stderr)
                tag = f"{model} {sampler} (BLAS {blas}) rep {rep}"
                lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
                if r.returncode != 0 or not lines:
                    failed.append((model, sampler, blas, rep))
                    print(f"{tag}: FAILED (exit {r.returncode})\n{r.stderr[-4000:]}", flush=True)
                    continue
                rec = json.loads(lines[-1][len("RESULT "):])
                benchmark_source.require_unchanged(source)
                rec.update(source=source, rep=rep, total_s=total, leftover_processes=leftover)
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{tag}: compile {rec['compile_s']:.1f}s, sampling "
                      f"{rec['sampling_s']:.2f}s, total {total:.1f}s, min ESS bulk {rec['min_ess_bulk']:.0f} "
                      f"tail {rec['min_ess_tail']:.0f}, ESS/s {rec['ess_bulk_per_s']:.0f}, max R-hat "
                      f"{rec['max_rhat']:.3f}, divergences {rec['divergences']}, processes left after exit "
                      f"{leftover}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} fit(s) failed: {failed}")


# ---------------------------------------------------------------- tables
def load(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]


def _cell(vals, fmt):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    med, lo, hi = np.median(vals), min(vals), max(vals)
    if len(vals) == 1 or lo == hi:
        return fmt(med)
    return f"{fmt(med)} ({fmt(lo)}..{fmt(hi)})"


def _num(x):
    if x >= 100:
        return f"{x:,.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def _summ(rec):
    return {k: dict(v) for k, v in rec["params"].items()}


def _blas(r):
    setting = r.get("blas_threads")
    return setting if setting in ("1", "default") else "unknown"


def _label(s, blas, show):
    if not show:
        return LABELS[s]
    return f"{LABELS[s]}, BLAS " + ("1 thread" if blas == "1" else blas)


def agreement(recs, ref="mojo"):
    """(model, sampler, BLAS setting) -> list of problems. Compare only fits with a
    matching reference seed and BLAS setting using
    nuts_bench.runners.posterior_disagreements: means more than mean_z_limit(n) combined
    Monte Carlo standard errors apart (Bonferroni over the n coordinates, alpha 1e-4), or
    standard deviations more than 20% apart."""
    from nuts_bench.runners import posterior_disagreements
    res = {}
    refs = {}
    for r in recs:
        # Two unknown thread settings do not establish a matched pair.
        if r["sampler"] == ref and r.get("seed") is not None and _blas(r) != "unknown":
            pair = (r["model"], _blas(r), r["seed"])
            if pair in refs:
                raise ValueError(f"duplicate reference fit: {pair}")
            refs[pair] = r
    for r in recs:
        if r["sampler"] == ref:
            continue
        key = (r["model"], r["sampler"], _blas(r))
        seed = r.get("seed")
        base = refs.get((r["model"], _blas(r), seed))
        # A missing pair makes the whole row incomplete, even if other seeds match.
        if base is None:
            res[key] = None
            continue
        problems = res.setdefault(key, [])
        if problems is None:
            continue
        if set(base["params"]) != set(r["params"]):
            problems.append(f"seed {seed}: different parameter names")
            continue
        bad = posterior_disagreements(_summ(r), _summ(base))
        if bad:
            problems.append(f"seed {seed}: " + "; ".join(bad[:3])
                            + (f"; and {len(bad) - 3} more" if len(bad) > 3 else ""))
    return res


def table(recs):
    for model in {r["model"] for r in recs}:
        protocols = {(r["machine"]["cpu"], r["machine"].get("os"), r["chains"], r["tune"], r["draws"],
                      json.dumps(r.get("size"), sort_keys=True)) for r in recs if r["model"] == model}
        if len(protocols) > 1:
            raise ValueError(f"mixed hosts or workloads for {model}, use separate result files")
    agree = agreement(recs)
    show = len({_blas(r) for r in recs}) > 1
    out = [("| Model | Sampler | Runs | Compile (s) | Sampling (s) | Total (s) | Min. bulk ESS | Min. tail ESS | "
           "Bulk ESS/s | Max. R-hat | Divergences | Agrees with pytensor-mojo |"),
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model in dict.fromkeys(r["model"] for r in recs):
        first = True
        for s, blas in [(s, b) for s in SAMPLERS for b in ("1", "default", "unknown")]:
            rs = [r for r in recs if r["model"] == model and r["sampler"] == s and _blas(r) == blas]
            if not rs:
                continue
            key = (model, s, blas)
            if s == "mojo":
                ag = "(reference)"
            elif agree.get(key) is None:
                ag = "missing paired reference"
            else:
                ag = "yes" if not agree[key] else f"**NO** ({len(agree[key])} of {len(rs)} runs)"
            out.append(f"| {model if first else ''} | {_label(s, blas, show)} | {len(rs)} | "
                       f"{_cell([r['compile_s'] for r in rs], _num)} | {_cell([r['sampling_s'] for r in rs], _num)} | "
                       f"{_cell([r['total_s'] for r in rs], _num)} | {_cell([r['min_ess_bulk'] for r in rs], _num)} | "
                       f"{_cell([r['min_ess_tail'] for r in rs], _num)} | {_cell([r['ess_bulk_per_s'] for r in rs], _num)} | "
                       f"{_cell([r['max_rhat'] for r in rs], lambda x: f'{x:.3f}')} | "
                       f"{_cell([r['divergences'] for r in rs], lambda x: f'{x:.0f}')} | {ag} |")
            first = False
    settings = sorted({(r["chains"], r["tune"], r["draws"]) for r in recs})
    machines = sorted({r["machine"]["cpu"] for r in recs})
    out += ["", "Settings (chains, tune, draws): " + ", ".join(map(str, settings)) + ". Machines: "
            + ", ".join(machines) + ". Cells: median (min..max) over runs."]
    if show:
        out.append("BLAS 1 thread: OMP/MKL/OPENBLAS/VECLIB thread variables set to 1; BLAS default: unset. "
                   "Each sampler is compared with the pytensor-mojo run of the same setting.")
    problems = [f"- {m} / {_label(s, b, show)}: {p}" for (m, s, b), ps in agree.items() for p in (ps or [])]
    if problems:
        out += ["", "Posterior disagreements with pytensor-mojo:", *problems]
    return "\n".join(out)


def _finite(value):
    return type(value) in (int, float) and np.isfinite(value)


def _check_metrics(r, line):
    """Validate the numbers used by table() and posterior_disagreements()."""
    for field in ("divergences", "leftover_processes"):
        if type(r.get(field)) is not int or r[field] < 0:
            raise ValueError(f"line {line}: invalid {field}")
    for field in ("compile_s", "sampling_s", "total_s", "min_ess_bulk", "min_ess_tail",
                  "ess_bulk_per_s", "max_rhat"):
        value = r.get(field)
        if not _finite(value) or value < 0 or (value == 0 and field != "compile_s"):
            raise ValueError(f"line {line}: invalid {field}")
    if not np.isclose(r["ess_bulk_per_s"], r["min_ess_bulk"] / r["sampling_s"], atol=0):
        raise ValueError(f"line {line}: inconsistent bulk ESS/s")
    params = r.get("params")
    if not isinstance(params, dict) or not params or len(params) != r.get("dim"):
        raise ValueError(f"line {line}: missing parameters for {r['model']}")
    for name, p in params.items():
        if (not isinstance(p, dict) or not all(_finite(p.get(k)) for k in ("mean", "sd", "mcse"))
                or p["sd"] <= 0 or p["mcse"] <= 0):
            raise ValueError(f"line {line}: invalid summary for {name}")


def protocol_table(recs, protocol):
    """Require complete, comparable records for the five- or eight-model benchmark."""
    from baselines.models import LARGE, SMALL

    if protocol == "five":
        models, samplers, draws = SMALL, ("mojo", "nutpie", "pymc"), 1000
    elif protocol == "eight":
        models, samplers, draws = SMALL + LARGE, SAMPLERS, 10_000
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    benchmark_source.check(recs)
    seeds = {(m, s): set() for m in models for s in samplers}
    hosts, versions, names = set(), {}, {}
    package_names = {}
    loads = []
    for line, r in enumerate(recs, 1):
        model, sampler, seed = r.get("model"), r.get("sampler"), r.get("seed")
        key = model, sampler
        if key not in seeds or type(seed) is not int:
            raise ValueError(f"line {line}: unexpected model, sampler or seed")
        if seed in seeds[key]:
            raise ValueError(f"line {line}: duplicate fit {key} seed {seed}")
        seeds[key].add(seed)
        if (r.get("chains"), r.get("tune"), r.get("draws")) != (4, 1000, draws) or r.get("size"):
            raise ValueError(f"line {line}: expected default model size, 4 chains, 1000 warmup, {draws} draws")
        if _blas(r) != "1" or any(r.get("blas_env", {}).get(k) != "1" for k in BLAS_VARS):
            raise ValueError(f"line {line}: expected single-threaded BLAS settings")
        # threadpoolctl can see several BLAS libraries, or none on Accelerate.
        for pool in r.get("blas") or []:
            if pool.get("user_api") == "blas" and pool.get("num_threads") not in (None, 1):
                raise ValueError(f"line {line}: BLAS reported {pool['num_threads']} threads, expected 1")
        machine = r.get("machine", {})
        host = tuple(machine.get(k) for k in ("cpu", "cores_logical", "os", "python"))
        if not all(host):
            raise ValueError(f"line {line}: missing machine information")
        hosts.add(host)
        # The worker reports Mojo and CmdStan versions only for their own fits.
        packages = r.get("versions", {})
        if not packages or package_names.setdefault(sampler, packages.keys()) != packages.keys():
            raise ValueError(f"line {line}: missing versions")
        for name, version in packages.items():
            if versions.setdefault(name, version) != version:
                raise ValueError(f"line {line}: mixed versions of {name}")
        load_avg = machine.get("load_1min")
        if not _finite(load_avg) or load_avg < 0:
            raise ValueError(f"line {line}: invalid load average")
        loads.append(load_avg)
        _check_metrics(r, line)
        params = r["params"].keys()
        if names.setdefault(model, params) != params:
            raise ValueError(f"line {line}: inconsistent parameters for {model}")
    if len(hosts) > 1:
        raise ValueError("mixed hosts or Python versions, use separate result files")
    for (model, sampler), runs in seeds.items():
        if len(runs) < 5:
            raise ValueError(f"{model} {sampler}: need at least 5 distinct seeds, found {len(runs)}")
        if runs != seeds[model, "mojo"]:
            raise ValueError(f"{model} {sampler}: unpaired seeds with pytensor-mojo")

    leftovers = sum(r["leftover_processes"] > 0 for r in recs)
    return (table(recs) + f"\n\nOne-minute load average ranged from {min(loads):.2f} to {max(loads):.2f}. "
            f"Fits with child processes still present at worker exit: {leftovers} of {len(recs)}.")


def tables(a):
    sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "bench")) if p not in sys.path]
    recs = load(a.out)
    print(protocol_table(recs, a.protocol) if a.protocol else table(recs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", run), ("worker", worker)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--sampler", required=True)
        p.add_argument("--chains", type=int, default=4)
        p.add_argument("--tune", type=int, default=1000)
        p.add_argument("--draws", type=int, default=10_000)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--size", default=None, help='data size override as JSON, e.g. \'{"N": 10000}\'')
        p.set_defaults(fn=fn)
        if name == "run":
            p.add_argument("--reps", type=int, default=1)
            p.add_argument("--resume", action="store_true", help="skip fits already present in --out")
            p.add_argument("--out", default=str(OUT))
            p.add_argument("--timeout", type=float, default=None, help="seconds per fit")
            p.add_argument("--blas-threads", default="1",
                           help="1 (BLAS thread variables set to 1), default (unset), or both: 1,default")
    p = sub.add_parser("tables")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--protocol", choices=("five", "eight"), help="require the complete paired protocol")
    p.set_defaults(fn=tables)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
