"""Where pytensor-mojo finds the Mojo compiler, the mojo-nuts sampler and its cache.

Each lookup works the same in a repository checkout as before packaging, and also from an
installed wheel (site-packages, no repository next to it). Environment variables win:

- ``PYTENSOR_MOJO_COMPILER``: the ``mojo`` executable;
- ``PYTENSOR_MOJO_SAMPLER``: the ``mojo-nuts`` executable;
- ``PYTENSOR_MOJO_CACHE``: the directory for generated sources and compiled libraries;
- ``PYTENSOR_MOJO_GPU_TARGET``: build GPU libraries for this accelerator (for example
  ``sm_89``) instead of the one on this machine; see `gpu_target`.
"""
from __future__ import annotations

import functools
import hashlib
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import sysconfig

__all__ = ["LIB_SUFFIX", "PACKAGE_DIR", "REPO", "atomic_write_text", "build_hint", "default_cache_dir", "find_mojo", "find_sampler", "gpu_build_flags", "gpu_source_digest", "gpu_target", "host_tag", "in_checkout", "lib_name", "mojo_env", "source_digest"]

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
REPO = PACKAGE_DIR.parent

# File suffix of the shared libraries that ``mojo build --emit shared-lib`` writes for the
# sampler ABI: ``.dylib`` on macOS, ``.so`` on Linux. The loaders (ctypes, mojo-nuts) do not
# look at it; it only keeps the names conventional. A cache from an older version may hold
# ``.dylib`` files on Linux: they are never looked up again, and each model is rebuilt once.
LIB_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"


def lib_name(stem: str) -> str:
    """File name of the shared library for ``stem``: ``lib<stem>.dylib`` on macOS,
    ``lib<stem>.so`` on Linux."""
    return f"lib{stem}{LIB_SUFFIX}"


@functools.lru_cache(maxsize=1)
def host_tag() -> str:
    """A short hash naming the processor this Python runs on.

    ``mojo build`` compiles for the host CPU and its instruction set, so a library built on
    one machine can die with an illegal instruction on another. Cached libraries are named
    with this tag (through `source_digest`), which keeps a cache directory shared between
    machines, such as a home directory on a cluster or a restored CI cache, safe: a library
    built for another processor is never loaded, and the model is compiled again.
    """
    parts = [sys.platform, platform.machine()]
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                               check=False, capture_output=True, text=True, timeout=10)
            parts.append(r.stdout.strip())
        else:
            # first processor only: its model and its instruction-set flags
            seen = {}
            with open("/proc/cpuinfo") as f:
                for line in f:
                    key, _, val = line.partition(":")
                    key = key.strip()
                    if key in ("model name", "flags", "Features", "CPU implementer", "CPU part") \
                            and key not in seen:
                        seen[key] = " ".join(sorted(val.split())) if key in ("flags", "Features") \
                            else val.strip()
            parts += [f"{k}={v}" for k, v in sorted(seen.items())]
    except (OSError, subprocess.SubprocessError):
        pass
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:8]


def source_digest(src: str, n: int = 12) -> str:
    """The cache key of generated source: a hash of the text and of `host_tag`."""
    return hashlib.sha256(f"{host_tag()}\0{src}".encode()).hexdigest()[:n]


def gpu_target() -> str | None:
    """The accelerator GPU libraries are built for: ``PYTENSOR_MOJO_GPU_TARGET``, else None
    (the accelerator ``mojo build`` finds on this machine).

    With a target such as ``sm_89`` (NVIDIA L4) the GPU builders pass ``--target-accelerator``
    to ``mojo build``, so NVIDIA code can be compiled, and its compile errors seen, on a machine
    without that GPU (CONTRIBUTING.md, "Testing the GPU paths"). Such a library is for
    inspection only: it cannot run on this machine's GPU.
    """
    return os.environ.get("PYTENSOR_MOJO_GPU_TARGET") or None


def gpu_build_flags() -> list[str]:
    """Extra ``mojo build`` arguments of the GPU builders: none unless `gpu_target` is set."""
    t = gpu_target()
    return ["--target-accelerator", t] if t else []


def gpu_source_digest(src: str) -> str:
    """`source_digest` of a GPU library. A library built for `gpu_target` gets a different key
    than the native one, so neither is ever loaded in place of the other; with no target set
    it is exactly `source_digest`."""
    t = gpu_target()
    return source_digest(src if t is None else f"{src}\0gpu-target={t}")


def in_checkout() -> bool:
    """True when the package is imported from a source checkout (not an installed wheel)."""
    return (REPO / "pixi.toml").is_file() and (REPO / "sampler" / "Cargo.toml").is_file()


def default_cache_dir() -> pathlib.Path:
    """``PYTENSOR_MOJO_CACHE``, else ``pytensor_mojo/__mojocache__`` in a checkout, else the
    per-user cache directory (``~/Library/Caches/pytensor-mojo`` on macOS,
    ``$XDG_CACHE_HOME/pytensor-mojo`` or ``~/.cache/pytensor-mojo`` elsewhere)."""
    env = os.environ.get("PYTENSOR_MOJO_CACHE")
    if env:
        return pathlib.Path(env)
    if in_checkout():
        return PACKAGE_DIR / "__mojocache__"
    if sys.platform == "darwin":
        base = pathlib.Path.home() / "Library" / "Caches"
    else:
        base = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache")
    return base / "pytensor-mojo"


def _env_bin_dirs() -> list[pathlib.Path]:
    """bin directories of the running interpreter's environment, found without PATH: the
    scripts dir (a venv's bin), the interpreter's own dir, and the base / conda prefix (a venv
    made from a pixi or conda Python keeps ``mojo`` in the base env's bin)."""
    dirs = []
    for p in (sysconfig.get_path("scripts"), pathlib.Path(sys.executable).parent,
              pathlib.Path(sys.prefix) / "bin", pathlib.Path(sys.base_prefix) / "bin",
              os.environ.get("CONDA_PREFIX") and pathlib.Path(os.environ["CONDA_PREFIX"]) / "bin"):
        if p and pathlib.Path(p) not in dirs:
            dirs.append(pathlib.Path(p))
    return dirs


def _first_executable(name: str) -> pathlib.Path | None:
    for d in _env_bin_dirs():
        c = d / name
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def find_mojo() -> str:
    """The ``mojo`` compiler: ``PYTENSOR_MOJO_COMPILER``, then the running Python
    environment's bin directories, then ``mojo`` on ``PATH``.

    ``pip install pytensor-mojo`` installs the compiler (the ``mojo-compiler`` package on
    PyPI) next to the running Python, so that one is preferred over another ``mojo`` that
    happens to come first on ``PATH`` and may be a different version. A conda or pixi
    environment with ``mojo`` from ``https://conda.modular.com/max`` works the same way."""
    env = os.environ.get("PYTENSOR_MOJO_COMPILER")
    if env:
        return env
    found = _first_executable("mojo")
    if found:
        return str(found)
    on_path = shutil.which("mojo")
    if on_path:
        return on_path
    raise FileNotFoundError(
        "mojo compiler not found: run `pip install mojo-compiler` in this Python "
        "environment (or `pixi add mojo` from the conda channel "
        "https://conda.modular.com/max), or set PYTENSOR_MOJO_COMPILER")


def mojo_env(mojo: str) -> dict | None:
    """Environment for running ``mojo``: None (inherit) when ``MODULAR_HOME`` is set, as it
    is in an activated pixi or conda env. Otherwise, if ``mojo`` lives in a conda prefix,
    set ``MODULAR_HOME=<prefix>/share/max`` as that env's activation script would; without
    it ``mojo build`` cannot find its standard library."""
    if os.environ.get("MODULAR_HOME"):
        return None
    home = pathlib.Path(mojo).resolve().parent.parent / "share" / "max"
    if not home.is_dir():
        return None
    return {**os.environ, "MODULAR_HOME": str(home)}


def atomic_write_text(path: pathlib.Path, text: str) -> None:
    """Write ``text`` to ``path`` so that another process never sees a partial file: write a
    private file next to it, then rename. Processes that write the same cache entry at the
    same time write the same content, so whichever rename lands last changes nothing."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def build_hint(output: str) -> str:
    """A sentence to append to a failed ``mojo build`` error when the cause is the machine and
    not the model, else ``""``. Mojo links through the system C compiler, which is the one
    thing ``pip install`` cannot bring."""
    if "unable to find suitable c compiler" not in output:
        return ""
    if sys.platform == "darwin":
        fix = "install the Xcode command-line tools with `xcode-select --install`"
    else:
        fix = ("install one, for example `sudo apt-get install gcc libc6-dev` on Debian or "
               "Ubuntu, or `sudo dnf install gcc` on Fedora")
    return f"\nMojo needs a C compiler to link the compiled model: {fix}, then run again."


def find_sampler() -> pathlib.Path:
    """Locate the mojo-nuts binary.

    Order: the ``PYTENSOR_MOJO_SAMPLER`` environment variable, ``mojo-nuts`` on ``PATH``,
    the running Python environment's bin directory (where the wheel installs it), then
    ``sampler/target/release/mojo-nuts`` in a repository checkout (``pixi run build-sampler``).
    """
    env = os.environ.get("PYTENSOR_MOJO_SAMPLER")
    if env:
        return pathlib.Path(env)
    on_path = shutil.which("mojo-nuts")
    if on_path:
        return pathlib.Path(on_path)
    found = _first_executable("mojo-nuts")
    if found:
        return found
    local = REPO / "sampler" / "target" / "release" / "mojo-nuts"
    if local.exists():
        return local
    raise FileNotFoundError(
        "mojo-nuts not found: reinstall with `pip install --force-reinstall pytensor-mojo` (the "
        "wheel carries it), or in a repository checkout run `pixi run build-sampler`, or set "
        "PYTENSOR_MOJO_SAMPLER")
