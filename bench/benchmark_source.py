"""Identify the code behind a resumable CPU benchmark, including local edits."""

import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
from importlib import metadata

ROOT = pathlib.Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(root=ROOT, *, extra_patterns=(), sampler=None):
    # Hash source inputs rather than "git status": two different edits can both
    # be dirty, and writing benchmark results itself changes the working tree.
    paths = ("pytensor_mojo/*.py", "nuts_bench/*.py", "bench/*.py", "bench/posteriordb/*.py",
             "bench/baselines/*.py", "bench/baselines/stan/*.stan", "sampler/src/**/*.rs",
             "sampler/Cargo.toml", "sampler/Cargo.lock", "pixi.lock")
    source = hashlib.sha256()
    for pattern in (*paths, *extra_patterns):
        for path in sorted(root.glob(pattern)):
            source.update(f"{path.relative_to(root)}\0{digest(path)}\n".encode())
    revision = None
    if (root / ".git").exists():
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    packages = {}
    for name in ("pymc", "pytensor", "numpy", "numba", "nutpie", "arviz-stats", "mojo-compiler",
                 "numpyro", "jax", "jaxlib", "cmdstanpy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    local = root / "sampler/target/release/mojo-nuts"
    sampler = pathlib.Path(sampler or os.environ.get("PYTENSOR_MOJO_SAMPLER") or shutil.which("mojo-nuts") or local)
    return {"revision": revision, "source_sha256": source.hexdigest(), "python": platform.python_version(),
            "packages": packages, "sampler_sha256": digest(sampler) if sampler.is_file() else None}


def check(records, expected=None):
    """Allow archived reports, but never resume or combine unidentified measurements."""
    if not records:
        return
    source = records[0].get("source") if expected is None else expected
    if not source or any(r.get("source") != source for r in records):
        raise ValueError("missing or incompatible benchmark source, use a new --out file")


def require_unchanged(expected):
    if snapshot() != expected:
        raise ValueError("benchmark source changed during the run, leaving the last checkpoint intact")
