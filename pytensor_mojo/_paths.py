"""Where pytensor-mojo finds the Mojo compiler, the mojo-nuts sampler and its cache.

Each lookup works the same in a repository checkout as before packaging, and also from an
installed wheel (site-packages, no repository next to it). Environment variables win:

- ``PYTENSOR_MOJO_COMPILER``: the ``mojo`` executable;
- ``PYTENSOR_MOJO_SAMPLER``: the ``mojo-nuts`` executable;
- ``PYTENSOR_MOJO_CACHE``: the directory for generated sources and compiled libraries.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import sys
import sysconfig

__all__ = ["PACKAGE_DIR", "REPO", "in_checkout", "default_cache_dir", "find_mojo", "mojo_env", "find_sampler"]

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent
REPO = PACKAGE_DIR.parent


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
    """The ``mojo`` compiler: ``PYTENSOR_MOJO_COMPILER``, ``mojo`` on ``PATH``, then the
    running Python environment's bin directories. Mojo is not on PyPI; install it from the
    ``https://conda.modular.com/max`` conda channel (pixi or conda)."""
    env = os.environ.get("PYTENSOR_MOJO_COMPILER")
    if env:
        return env
    on_path = shutil.which("mojo")
    if on_path:
        return on_path
    found = _first_executable("mojo")
    if found:
        return str(found)
    raise FileNotFoundError(
        "mojo compiler not found: install Mojo from the conda channel "
        "https://conda.modular.com/max (e.g. `pixi add mojo`), put it on PATH, "
        "or set PYTENSOR_MOJO_COMPILER")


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
    raise FileNotFoundError("mojo-nuts not found: run `pixi run build-sampler` or set PYTENSOR_MOJO_SAMPLER")
