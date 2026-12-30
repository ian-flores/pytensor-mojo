"""Run the long Mac benchmark protocols in sequence, only on idle AC power.

Run from a clean checkout after the setup in docs/reproduce.md. The controller
uses the locked Pixi environment. Each experiment owns its own checkpoints.
"""

import argparse
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIVE = "hier_regression,poisson_glm,robust_studentt,beta_binomial,eight_schools"
EIGHT = FIVE + ",poisson_glm_large,hier_regression_large,geo_mmm_large"
BLAS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def protocols(out):
    run = ["pixi", "run", "--locked"]
    baseline = [*run, "-e", "baselines", "python", "bench/baselines/run.py"]
    fit = ["run", "--resume", "--chains", "4", "--tune", "1000", "--blas-threads", "1", "--reps", "5"]
    gallery = [*run, "-e", "gallery", "python", "bench/gallery/timing.py"]
    return {
        "posteriordb": [*run, "python", "bench/posteriordb/sweep.py", "--reps", "5", "--resume",
                        "--out", out / "posteriordb.json"],
        "five": [*baseline, *fit, "--model", FIVE, "--sampler", "mojo,nutpie,pymc",
                 "--draws", "1000", "--out", out / "five.jsonl"],
        "five-table": [*baseline, "tables", "--protocol", "five", "--out", out / "five.jsonl"],
        "single": [*run, "python", "bench/launch_bench.py", "single-thread", "--reps", "5",
                   "--out", out / "single.jsonl"],
        "large": [*run, "python", "bench/launch_bench.py", "large", "--reps", "5", "--chains", "4",
                  "--tune", "1000", "--draws", "10000", "--out", out / "large.jsonl"],
        "stan-check": [*run, "-e", "baselines", "python", "bench/baselines/check_stan.py",
                       "--models", EIGHT, "--points", "10", "--json", out / "stan-check.json"],
        "eight": [*baseline, *fit, "--model", EIGHT, "--sampler", "mojo,nutpie,nutpie-jax,pymc,numpyro,stan",
                  "--draws", "10000", "--out", out / "eight.jsonl"],
        "eight-table": [*baseline, "tables", "--protocol", "eight", "--out", out / "eight.jsonl"],
        "gallery": [*gallery, "--budget", "7200", "--reps", "5", "--out", out / "gallery.jsonl"],
        "pmf": [*gallery, "--notebooks", "probabilistic_matrix_factorization", "--as-written-only",
                "--budget", "43200", "--reps", "3", "--out", out / "pmf.jsonl"],
    }


def output(*cmd):
    return subprocess.check_output(cmd, text=True, cwd=ROOT)


def idle_seconds():
    # Treat missing power or input data as busy. HIDIdleTime is in nanoseconds.
    if "drawing from 'AC Power'" not in output("pmset", "-g", "batt"):
        return 0
    data = output("ioreg", "-r", "-c", "IOHIDSystem", "-d", "1")
    return min((int(n) / 1e9 for n in re.findall(r'"HIDIdleTime"\s*=\s*(\d+)', data)), default=0)


def ready():
    import psutil

    return idle_seconds() >= 300 and psutil.cpu_percent(interval=5) < 15 and idle_seconds() >= 300


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def recover(path, notebook=False):
    """Discard only an interrupted final write or uncommitted notebook."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        checkpoint = 0
        while line := f.readline():
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if not notebook or row["type"] == "notebook":
                checkpoint = f.tell()
        f.truncate(checkpoint)


def terminate_tree(pid):
    # Fit and notebook workers open their own sessions. A killpg on the
    # controller's child alone would leave them running during a pause.
    import psutil

    with contextlib.suppress(psutil.NoSuchProcess):
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
        for proc in processes:
            with contextlib.suppress(psutil.NoSuchProcess):
                proc.kill()
        psutil.wait_procs(processes, timeout=5)


def run_job(command, log):
    # Keep the display free to sleep. The assertion ends with this process.
    env = {**os.environ, **dict.fromkeys(BLAS, "1")}
    with log.open("a") as stream:
        proc = subprocess.Popen(["caffeinate", "-i", *command], cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                try:
                    return proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if idle_seconds() < 300:
                        return None
            return proc.returncode
        finally:
            if proc.poll() is None:
                terminate_tree(proc.pid)
                proc.wait()


def queue(out, once, *, large_only=False):
    path = out / "queue.json"
    revision = output("git", "rev-parse", "HEAD").strip()
    state = json.loads(path.read_text()) if path.exists() else {
        "revision": revision, "finished": [], "large_only": large_only,
    }
    if state["revision"] != revision:
        raise SystemExit("The source revision changed. Choose a fresh output directory.")
    if state.get("large_only", False) != large_only:
        raise SystemExit("The queue selection changed. Restore the original flags or use a fresh output directory.")
    prerequisites = {"five-table": "five", "eight": "stan-check", "eight-table": "eight"}
    failures = state["failures"] = {}
    for name, command in protocols(out).items():
        if large_only and name != "large":
            continue
        if name in state["finished"]:
            continue
        if name in prerequisites and prerequisites[name] not in state["finished"]:
            continue
        while True:
            state.update(current=name, status="waiting")
            save(path, state)
            while not ready():
                if once:
                    return
                time.sleep(60)
            if output("git", "rev-parse", "HEAD").strip() != revision or output("git", "status", "--porcelain"):
                raise SystemExit("Source changed. Restore the original clean checkout to resume.")
            for arg in command:
                if isinstance(arg, Path) and arg.suffix == ".jsonl":
                    recover(arg, name in ("gallery", "pmf"))
            state.update(status="running")
            save(path, state)
            code = run_job(command, out / f"{name}.log")
            if code is None:
                continue
            if code:
                failures[name] = code
                print(f"{name} exited with {code}, see {out / (name + '.log')}", flush=True)
            else:
                state["finished"].append(name)
            save(path, state)
            break
    state.update(current=None, status="failed" if failures else "finished")
    save(path, state)
    if failures:
        raise SystemExit(f"Failed protocols: {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="exit instead of waiting for an idle period")
    parser.add_argument("--large-only", action="store_true", help="run just the three large models with both samplers")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("idle power and input checks require macOS")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with (out / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue(out, args.once, large_only=args.large_only)


if __name__ == "__main__":
    main()
