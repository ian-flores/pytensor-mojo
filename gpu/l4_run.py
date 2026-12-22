"""Every GPU measurement issue #56 needs, in one command, cheapest step first.

Steps (each writes as it goes, so a dropped connection loses at most the measurement in
progress; rerunning the same command skips records already written, and skips a roundtrip,
accuracy or chains command whose output file exists):

  tests      the GPU test files                                 -> tests.log
  roundtrip  issue #63: time of each stage of a GPU call (gpu/roundtrip_stages.py), float32
             and (NVIDIA only) float64                -> bench/gpu-roundtrip/nvidia_l4_<dtype>.json
  accuracy   issue #63: logp and gradient error with and without the device reduction
             (gpu/reduce_accuracy.py)       -> bench/gpu-roundtrip/accuracy_nvidia_l4_<dtype>.json
  chains     many-chain HMC against CPU NUTS for the five models (gpu/chains_check.py, the
             warmup of #98)                                     -> chains_<dtype>.jsonl
  match    posterior of the GPU path against the CPU path, the five benchmark models at their
           benchmark sizes, and HLR, Poisson GLM and robust Student-t at 1,000,000 rows,
           float32 and (NVIDIA only) float64                    -> match.jsonl, match.log
  sweep    one logp-and-gradient evaluation, GPU against 1 and 4 CPU threads, 1e4 to 3e6 rows,
           float32 and (NVIDIA only) float64                    -> sweep.jsonl, sweep.log
  compare  sampling at 1M rows: GPU, pytensor-mojo on 4 CPU threads, and nutpie on the same
           machine with one BLAS thread and at the BLAS default -> compare.jsonl, compare.log

Run on the NVIDIA machine from the repository root, inside a terminal multiplexer:

  pixi run build && pixi run build-sampler
  pixi run python gpu/l4_run.py --out bench/gcp/gpu-l4/issue56

``--quick`` runs every step at small sizes and few draws (a few minutes on a laptop), to check
the pipeline; all its output, the #63 JSON files included, goes to ``--out``. On a Mac (no
--quick) the #63 files are named ``apple_m1pro_*`` instead of ``nvidia_l4_*``. The records are read by docs/gen/build_assets.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECK = ROOT / "gpu" / "generated_check.py"
GPU_TESTS = ["tests/test_gpu.py", "tests/test_gpu_codegen.py", "tests/test_gpu_chains.py",
             "tests/test_gpu_roundtrip.py"]
STEPS = ["tests", "roundtrip", "accuracy", "chains", "match", "sweep", "compare"]

# Rough wall time per step on a g2-standard-8 (one L4, 8 vCPUs), from the earlier L4 runs in
# bench/gcp/gpu-l4/ (test suite 11 min; 1M-row NUTS with 10,000 draws: GPU 1-4 min, 4 CPU
# threads 6-12 min; nutpie at 1M rows about 20 min per model and BLAS setting) and from the
# Apple runs of the #63 scripts (bench/gpu-roundtrip/), which are dominated by compiling.
ESTIMATE_MIN = {"tests": 15, "roundtrip": 25, "accuracy": 10, "chains": 15, "match": 90, "sweep": 60,
                "compare": 210}
ESTIMATE_QUICK_MIN = {"tests": 15, "roundtrip": 2, "accuracy": 1, "chains": 2, "match": 6, "sweep": 3,
                      "compare": 3}


def is_apple():
    return sys.platform == "darwin"


def plan(a):
    """(step, label, argv, creates) for every command, in order. ``creates``: a file the
    command writes only when it finishes; the command is skipped if it exists."""
    py = [sys.executable, str(CHECK)]
    dtypes = ["float32"] if is_apple() else ["float32", "float64"]
    note = ["--note", a.note] if a.note else []
    out = pathlib.Path(a.out)
    cmds = []
    if "tests" in a.steps:
        cmds.append(("tests", "GPU test files", [sys.executable, "-m", "pytest", "-q", *GPU_TESTS], None))
    gpu = "apple_m1pro" if is_apple() else "nvidia_l4"
    rt = out if a.quick else ROOT / "bench" / "gpu-roundtrip"
    f64 = lambda d: ["--float64"] if d == "float64" else []  # noqa: E731
    if "roundtrip" in a.steps:
        q = ["--reps", "5", "--rows", "10000", "--chains", "256"] if a.quick else []
        for d in dtypes:
            j = rt / f"{gpu}_{d}.json"
            cmds.append(("roundtrip", f"GPU call stages, {d}",
                         [sys.executable, str(ROOT / "gpu" / "roundtrip_stages.py"), *f64(d), *q, "--json", str(j)], j))
    if "accuracy" in a.steps:
        q = ["--models", "poisson", "--rows", "10000", "--points", "3"] if a.quick else []
        for d in dtypes:
            j = rt / f"accuracy_{gpu}_{d}.json"
            cmds.append(("accuracy", f"device reduction accuracy, {d}",
                         [sys.executable, str(ROOT / "gpu" / "reduce_accuracy.py"), *f64(d), *q, "--json", str(j)], j))
    if "chains" in a.steps:
        q = ["--models", "eight_schools", "--chains", "128", "--tune", "50", "--draws", "20", "--cpu-draws", "200"] \
            if a.quick else []
        for d in dtypes:
            cmds.append(("chains", f"many-chain HMC against CPU NUTS, {d}",
                         [sys.executable, str(ROOT / "gpu" / "chains_check.py"), *f64(d), *q], out / f"chains_{d}.jsonl"))
    if "match" in a.steps:
        draws = ["--tune", "100", "--draws", "100", "--many-chains", "128"] if a.quick else \
                ["--tune", "1000", "--draws", "10000", "--many-chains", "1024"]
        for d in dtypes:
            cmds.append(("match", f"posterior match, {d}",
                         py + ["--match", *(["--float64"] if d == "float64" else []), *draws,
                               "--out", str(out / "match.jsonl"), *note], None))
        # the same check at a size where the GPU is meant to be used (32-bit rounding error grows
        # with the rows); the Beta-Binomial is left out, its draws at 1M groups do not fit in memory
        big = ["--tune", "100", "--draws", "100", "20000"] if a.quick else ["--tune", "1000", "--draws", "2000", "1000000"]
        for d in dtypes:
            cmds.append(("match", f"posterior match at {big[-1]} rows, {d}",
                         py + ["--match", *(["--float64"] if d == "float64" else []), *big,
                               "--models", "hlr,poisson_glm,robust_studentt",
                               "--out", str(out / "match.jsonl"), *note], None))
    if "sweep" in a.steps:
        sizes = ["--repeats", "2", "--min-s", "0.05", "10000", "50000"] if a.quick else ["--repeats", "5"]
        for d in dtypes:
            cmds.append(("sweep", f"crossover sweep, {d}",
                         py + ["--sweep", *(["--float64"] if d == "float64" else []), *sizes,
                               "--out", str(out / "sweep.jsonl"), *note], None))
    if "compare" in a.steps:
        # quick: the Beta-Binomial is left out; at 20,000 groups and 50 warmup draws NUTS still
        # takes very long trajectories
        size = ["--tune", "50", "--draws", "50", "--models", "hlr,poisson_glm,robust_studentt", "20000"] if a.quick else ["--tune", "1000", "--draws", "10000", "1000000"]
        cmds.append(("compare", "GPU, CPU and nutpie at 1M rows" if not a.quick else "GPU, CPU and nutpie (quick)",
                     py + ["--compare", "--dtypes", ",".join(dtypes), *size, "--out", str(out / "compare.jsonl"), *note], None))
    return cmds


def run(step, label, argv, out, capture=None):
    """Run one command, copying its output line by line to the terminal and to <step>.log.
    ``capture``: also copy the lines that are JSON objects to ``capture.partial``, renamed to
    ``capture`` when the command exits 0."""
    log = out / f"{step}.log"
    t0 = time.perf_counter()
    part = capture.with_name(capture.name + ".partial") if capture else None
    cap = part.open("w") if part else None
    with log.open("a") as f:
        f.write(f"\n# {time.strftime('%Y-%m-%dT%H:%M:%S')} {label}\n# {' '.join(argv)}\n")
        f.flush()
        p = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
            if cap and line.startswith("{"):
                cap.write(line)
                cap.flush()
        rc = p.wait()
        if cap:
            cap.close()
            if rc == 0:
                part.replace(capture)
        f.write(f"# exit {rc} after {time.perf_counter() - t0:.0f} s\n")
    return rc, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="output directory (default: bench/gcp/gpu-l4/issue56, "
                                                "or a new temporary directory with --quick)")
    ap.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated subset of {STEPS}")
    ap.add_argument("--quick", action="store_true", help="small sizes and few draws, to check the pipeline")
    ap.add_argument("--note", default="", help="stored with every record, e.g. 'machine not idle'")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    a = ap.parse_args()
    a.steps = [s for s in a.steps.split(",") if s]
    if unknown := set(a.steps) - set(STEPS):
        ap.error(f"unknown steps {sorted(unknown)}")
    if a.out is None:
        a.out = tempfile.mkdtemp(prefix="gpu-quick-") if a.quick else str(ROOT / "bench" / "gcp" / "gpu-l4" / "issue56")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sys.path[:0] = [str(ROOT), str(ROOT / "gpu")]
    from generated_check import machine
    info = machine(a.note)
    (out / "machine.json").write_text(json.dumps(info, indent=1) + "\n")
    if not is_apple():
        r = subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True)
        (out / "nvidia-smi.txt").write_text(r.stdout + r.stderr)

    cmds = plan(a)
    est = ESTIMATE_QUICK_MIN if a.quick else ESTIMATE_MIN
    per_step = {s: sum(1 for c in cmds if c[0] == s) for s in a.steps}
    print(f"Output: {out}\nGPU: {info['gpu']}   CPU: {info['cpu']} ({info['cpus']} threads)\n"
          f"Estimated wall time{' (quick)' if a.quick else ' on an L4 (g2-standard-8)'}:")
    for s in a.steps:
        print(f"  {s:<10} about {est[s]} min  ({per_step[s]} command{'s' if per_step[s] != 1 else ''})")
    print(f"  total      about {sum(est[s] for s in a.steps)} min\n", flush=True)
    if a.dry_run:
        for c in cmds:
            print(c[0], " ".join(c[2]))
        return

    failed = []
    for step, label, argv, creates in cmds:
        if creates is not None and creates.exists():
            print(f"=== {step}: {label}: skipped, {creates} exists", flush=True)
            continue
        print(f"=== {step}: {label}", flush=True)
        rc, sec = run(step, label, argv, out, capture=creates if step == "chains" else None)
        print(f"=== {step}: {label}: exit {rc}, {sec / 60:.1f} min", flush=True)
        if rc != 0:
            failed.append(f"{label} (exit {rc})")
    print(f"\nDone. Records in {out}." + (f" Failed: {'; '.join(failed)}" if failed else " All steps exited 0."))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
