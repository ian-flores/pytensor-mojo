"""Where the time of a GPU round trip goes, stage by stage (issue #63).

Large data (``sample(model, device="gpu")``, ``pytensor_mojo.gpucodegen``): one logp-and-gradient
call of the generated library, for each model and row count. The plain library is timed call by
call (wall time from Python, ctypes included). A second build with ``profile=True`` synchronizes
after every GPU stage and records, per GPU loop: packing the parameters, copying them to the
device, packing and copying per-row host arrays, the kernel (launch, run and synchronize), the
device reduction, copying the partial sums and stored rows back, the host reduction and
unpacking stored rows. ``cpu_code`` is the rest of the library call (the model's CPU loops and
priors), ``ctypes`` the rest of the Python call. A profiled call has one synchronize per stage,
so its stages add up to more than a plain call; ``sync_empty_us`` is the cost of one
synchronize with nothing enqueued.

Variants: ``baseline`` (the generator before issue #63: plain host memory, partial sums added on
the host); ``device_reduce`` (partial sums folded on the device into 256 per sum, which the host adds);
``host_buffers`` (copies staged through ``enqueue_create_host_buffer`` memory); ``both``;
``default`` (what ``sample(model, device="gpu")`` builds now: host buffers, device reduction for
loops with at least ``gpucodegen.DEVICE_REDUCE_MIN`` partial sums).

Many chains (``gpu_chains``): one HMC transition of every chain of a small model, split into the
inverse mass matrix upload, the kernel (launch, run and synchronize), the accept-rate read-back
and its mean on the host (what warmup does every transition), and the position read-back (what
sampling does every transition). ``resend_mass_us`` vs ``keep_mass_us`` is one transition with
and without the mass matrix upload (``sample_chains`` now skips it when the matrix is
unchanged).

Every number is the median (and minimum) over ``--reps`` repetitions; other GPU work on the
machine adds noise, so differences under about 20% mean little.

Usage: python gpu/roundtrip_stages.py [--float64] [--models poisson,row_effects]
       [--rows 10000 100000 1000000] [--variants baseline,device_reduce,host_buffers,both]
       [--chain-model eight_schools] [--chains 256 4096 65536] [--leapfrog 8]
       [--reps 200] [--skip-data] [--skip-chains] [--json out.json]
"""
import argparse
import json
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "gpu"), str(ROOT / "bench")]

VARIANTS = {
    "baseline": {"device_reduce": False, "host_buffers": False},   # the generator before issue #63
    "device_reduce": {"device_reduce": True, "host_buffers": False},
    "host_buffers": {"device_reduce": False, "host_buffers": True},
    "both": {"device_reduce": True, "host_buffers": True},
    "default": {},                                                # what sample(device="gpu") builds
}


def _stats(xs):
    xs = np.asarray(xs, float)
    return {"median": round(float(np.median(xs)), 2), "min": round(float(np.min(xs)), 2)}


def _wall_us(f, reps, warm=5):
    for _ in range(warm):
        f()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        f()
        out.append((time.perf_counter_ns() - t0) / 1e3)
    return out


def data_case(which, n, variant, dtype, reps):
    import generated_check as gcheck

    from pytensor_mojo import gpucodegen as gc
    model = gcheck.MODELS[which](n)
    opts = VARIANTS[variant]
    name = f"rts_{which}_{n}_{dtype}_{variant}"
    so, data, dim, info = gc.compile_model_gpu(model, name, dtype, **opts)
    q = np.random.default_rng(0).normal(scale=0.3, size=dim)
    g = gc.GpuModel(so, name, data, dim)
    try:
        rc, lp, _grad = g(q)
        assert rc == 0, rc
        plain = _wall_us(lambda: g(q), reps)
    finally:
        g.close()
    kerns = info["gpu_kernels"]
    so, data, dim, _ = gc.compile_model_gpu(model, name + "_prof", dtype, profile=True, **opts)
    g = gc.GpuModel(so, name + "_prof", data, dim)
    try:
        rc, lp2, _ = g(q)
        assert rc == 0, rc
        for _ in range(5):
            g(q)
        g.profile(reset=True)
        per = {s: [] for s in gc.STAGES}
        cpu, ctyp, prof_call = [], [], []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            g(q)
            wall = time.perf_counter_ns() - t0
            st, inside = g.profile(reset=True)
            tot = st.sum(axis=0)            # summed over the GPU loops
            for s, v in zip(gc.STAGES, tot):
                per[s].append(v / 1e3)
            cpu.append((inside - st.sum()) / 1e3)
            ctyp.append((wall - inside) / 1e3)
            prof_call.append(wall / 1e3)
        sync = g.sync_ns(200) / 1e3
    finally:
        g.close()
    stages = {s: _stats(v) for s, v in per.items() if np.any(np.asarray(v) > 0)}
    stages["cpu_code"] = _stats(cpu)
    stages["ctypes"] = _stats(ctyp)
    itemsize = 4 if dtype == "float32" else 8
    up = sum(k["n_scalars"] + k["rows"] * k["uploads"] for k in kerns) * itemsize
    down = sum((k["device_reduce"] * gc.BLOCK or k["n_threads"] * k["n_partials"])
               + k["rows"] * sum(k.get("readback", [])) for k in kerns) * itemsize
    return {"path": "large_data", "model": which, "rows": n, "dim": dim, "dtype": dtype, "variant": variant, "options": info["options"],
                "device_reduce": [k["device_reduce"] for k in kerns],
                "gpu_loops": len(kerns), "threads": [k["n_threads"] for k in kerns],
                "partials_per_thread": [k["n_partials"] for k in kerns],
                "bytes_up_per_call": up, "bytes_down_per_call": down,
                "call_us": _stats(plain), "profiled_call_us": _stats(prof_call), "sync_empty_us": round(sync, 2),
                "stages_us": stages, "logp_diff_profiled": float(abs(lp2 - lp))}


def chain_case(which, chains, dtype, reps, n_leap):
    import chains_check

    from pytensor_mojo import gpu_chains as gch
    from pytensor_mojo.sample import initial_point
    model = chains_check.models()[which]()
    cm = gch.compile_model_chains(model, f"rtc_{which}_{dtype}", dtype)
    D = cm.dim
    rng = np.random.default_rng(1)
    x0 = initial_point(model)
    q0 = (x0 + rng.uniform(-0.5, 0.5, size=(chains, D))).astype(cm.dtype)
    m = np.ones(D, cm.dtype)
    pos = np.empty((chains, D), cm.dtype)
    it = [0]

    def step(resend):
        cm.step(0.02, n_leap, it[0], 1, m, resend=resend)
        it[0] += 1

    try:
        cm.start(q0)
        step(True)
        cm.sync()
        res = {}
        res["sync_empty_us"] = _wall_us(cm.sync, reps)
        res["resend_mass_us"] = _wall_us(lambda: (step(True), cm.sync()), reps)
        res["keep_mass_us"] = _wall_us(lambda: (step(False), cm.sync()), reps)
        res["enqueue_step_us"] = _wall_us(lambda: (step(False), None), reps)   # returns before the GPU is done
        cm.sync()
        res["d2h_accept_us"] = _wall_us(cm.accept, reps)
        acc = cm.accept()
        res["host_mean_us"] = _wall_us(lambda: float(acc.mean()), reps)
        res["d2h_positions_us"] = _wall_us(lambda: cm.positions(pos), reps)
        # a warmup transition as sample_chains runs it (mass matrix unchanged), and a sampling one
        res["warmup_transition_us"] = _wall_us(lambda: (step(False), float(cm.accept().mean())), reps)
        res["sampling_transition_us"] = _wall_us(lambda: (step(False), cm.positions(pos)), reps)
    finally:
        cm.close()
    return {"path": "many_chains", "model": which, "chains": chains, "dim": D, "dtype": dtype, "n_leapfrog": n_leap,
                "bytes_mass": D * cm.dtype.itemsize, "bytes_accept": chains * cm.dtype.itemsize,
                "bytes_positions": chains * D * cm.dtype.itemsize,
                "stages_us": {k: _stats(v) for k, v in res.items()}}


def machine():
    out = {"platform": platform.platform(), "processor": platform.processor() or platform.machine()}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           check=False, capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            out["gpu"] = r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=False, capture_output=True, text=True)
            out["gpu"] = r.stdout.strip() + " (integrated GPU, Metal)"
        except OSError:
            pass
    return out


def _fmt(d):
    return " ".join(f"{k}={v['median']:.0f}" for k, v in d.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--float64", action="store_true", help="64-bit on the device (not on Apple GPUs)")
    ap.add_argument("--models", default="poisson,row_effects", help="large-data models from generated_check.py")
    ap.add_argument("--rows", nargs="+", type=lambda a: int(float(a)), default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--chain-model", default="eight_schools", help="a model from chains_check.py")
    ap.add_argument("--chains", nargs="+", type=lambda a: int(float(a)), default=[256, 4096, 65536])
    ap.add_argument("--leapfrog", type=int, default=8)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-chains", action="store_true")
    ap.add_argument("--json", help="write all results to this file")
    a = ap.parse_args()
    dtype = "float64" if a.float64 else "float32"
    results = []
    if not a.skip_data:
        for w in a.models.split(","):
            for n in a.rows:
                for v in a.variants.split(","):
                    r = data_case(w, n, v, dtype, a.reps)
                    results.append(r)
                    print(f"{w:<12} N={n:>9,} {v:<14} call {r['call_us']['median']:8.0f} us (min "
                          f"{r['call_us']['min']:.0f})  sync {r['sync_empty_us']:.0f}  stages: {_fmt(r['stages_us'])}",
                          flush=True)
    if not a.skip_chains:
        for c in a.chains:
            r = chain_case(a.chain_model, c, dtype, a.reps, a.leapfrog)
            results.append(r)
            print(f"{a.chain_model:<12} chains={c:>7,} {_fmt(r['stages_us'])}", flush=True)
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps({
            "issue": 63, "dtype": dtype, "reps": a.reps, "statistic": "median and min over reps, in microseconds",
            "machine": machine(), "argv": sys.argv[1:], "results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
