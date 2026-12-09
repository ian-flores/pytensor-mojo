"""pytensor_mojo._paths: where the mojo compiler, mojo-nuts and the cache are found,
in a checkout and in an installed (site-packages) layout."""
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pytensor_mojo import _paths  # noqa: E402


def _exe(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def installed(monkeypatch, tmp_path):
    """Pretend the package was imported from site-packages: no repo next to it, nothing on PATH."""
    for v in ("PYTENSOR_MOJO_CACHE", "PYTENSOR_MOJO_SAMPLER", "PYTENSOR_MOJO_COMPILER", "MODULAR_HOME"):
        monkeypatch.delenv(v, raising=False)
    site = tmp_path / "venv" / "lib" / "site-packages"
    monkeypatch.setattr(_paths, "PACKAGE_DIR", site / "pytensor_mojo")
    monkeypatch.setattr(_paths, "REPO", site)
    monkeypatch.setattr(_paths.shutil, "which", lambda name: None)
    bindir = tmp_path / "venv" / "bin"
    monkeypatch.setattr(_paths, "_env_bin_dirs", lambda: [bindir])
    return tmp_path


def test_checkout_defaults_unchanged(monkeypatch):
    monkeypatch.delenv("PYTENSOR_MOJO_CACHE", raising=False)
    assert _paths.in_checkout()
    assert _paths.default_cache_dir() == ROOT / "pytensor_mojo" / "__mojocache__"


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTENSOR_MOJO_CACHE", str(tmp_path / "c"))
    monkeypatch.setenv("PYTENSOR_MOJO_SAMPLER", str(tmp_path / "s"))
    monkeypatch.setenv("PYTENSOR_MOJO_COMPILER", str(tmp_path / "m"))
    assert _paths.default_cache_dir() == tmp_path / "c"
    assert _paths.find_sampler() == tmp_path / "s"
    assert _paths.find_mojo() == str(tmp_path / "m")


def test_installed_layout(installed, monkeypatch):
    assert not _paths.in_checkout()
    cache = _paths.default_cache_dir()
    assert "site-packages" not in str(cache) and cache.name == "pytensor-mojo"
    with pytest.raises(FileNotFoundError, match="mojo-nuts not found"):
        _paths.find_sampler()
    with pytest.raises(FileNotFoundError, match="pip install mojo-compiler"):
        _paths.find_mojo()
    nuts = _exe(installed / "venv" / "bin" / "mojo-nuts")
    mojo = _exe(installed / "venv" / "bin" / "mojo")
    assert _paths.find_sampler() == nuts
    assert _paths.find_mojo() == str(mojo)


def test_mojo_env_sets_modular_home(installed, monkeypatch):
    mojo = _exe(installed / "env" / "bin" / "mojo")
    assert _paths.mojo_env(str(mojo)) is None            # not a conda prefix: inherit
    (installed / "env" / "share" / "max").mkdir(parents=True)
    env = _paths.mojo_env(str(mojo))
    assert env["MODULAR_HOME"] == str((installed / "env" / "share" / "max").resolve())
    assert env["PATH"] == os.environ["PATH"]
    monkeypatch.setenv("MODULAR_HOME", "/already/set")
    assert _paths.mojo_env(str(mojo)) is None


def test_environment_mojo_wins_over_path(installed, monkeypatch):
    """The mojo that pip put next to the running Python (the pinned dependency) is used even
    when another mojo, possibly another version, comes first on PATH."""
    other = _exe(installed / "elsewhere" / "bin" / "mojo")
    monkeypatch.setattr(_paths.shutil, "which", lambda name: str(other))
    assert _paths.find_mojo() == str(other)             # nothing in the environment: PATH
    mine = _exe(installed / "venv" / "bin" / "mojo")
    assert _paths.find_mojo() == str(mine)


def test_pyproject_depends_on_the_pypi_compiler():
    """`pip install pytensor-mojo` must bring the Mojo compiler with it."""
    import tomllib
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert any(d.replace(" ", "").startswith("mojo-compiler>=1.2,<1.3") for d in meta["dependencies"])


def test_build_hint_names_the_missing_c_compiler(monkeypatch):
    """Mojo links through the system C compiler; say how to get one instead of only
    repeating mojo's one-line error."""
    err = "/usr/local/bin/mojo: error: unable to find suitable c compiler for linking"
    monkeypatch.setattr(_paths.sys, "platform", "linux")
    assert "apt-get install gcc" in _paths.build_hint(err)
    monkeypatch.setattr(_paths.sys, "platform", "darwin")
    assert "xcode-select --install" in _paths.build_hint(err)
    assert _paths.build_hint("error: use of unknown declaration 'x'") == ""


def test_atomic_write_text_leaves_only_the_target(tmp_path):
    target = tmp_path / "model.mojo"
    _paths.atomic_write_text(target, "a")
    _paths.atomic_write_text(target, "b")
    assert target.read_text() == "b"
    assert [p.name for p in tmp_path.iterdir()] == ["model.mojo"]


def test_library_names_follow_the_platform():
    """Compiled model libraries are lib<name>.dylib on macOS and lib<name>.so on Linux, and
    every code generator names its library through the one helper."""
    expected = ".dylib" if sys.platform == "darwin" else ".so"
    assert _paths.LIB_SUFFIX == expected
    assert _paths.lib_name("m_abc123") == f"libm_abc123{expected}"
    for mod in ("ndcodegen.py", "gpucodegen.py", "gpu_chains.py", "hlr_ref.py"):
        src = (ROOT / "pytensor_mojo" / mod).read_text()
        # gpu_chains builds through gpucodegen.build_library, which names the library
        assert ".dylib" not in src and ("lib_name(" in src or "gcg.build_library(" in src), mod


def test_cache_key_depends_on_the_host_cpu(monkeypatch):
    """Mojo compiles for the host CPU, so a library built on one machine must not be loaded
    on another: the cache key hashes the source together with a tag for the processor."""
    tag = _paths.host_tag()
    assert len(tag) == 8 and tag == _paths.host_tag()
    here = _paths.source_digest("fn f() {}")
    assert here == _paths.source_digest("fn f() {}") and len(here) == 12
    assert here != _paths.source_digest("fn g() {}")
    assert len(_paths.source_digest("fn f() {}", 16)) == 16
    monkeypatch.setattr(_paths, "host_tag", lambda: "another0")
    assert _paths.source_digest("fn f() {}") != here
    for mod in ("ndcodegen.py", "gpucodegen.py", "gpu_chains.py", "linker.py"):
        src = (ROOT / "pytensor_mojo" / mod).read_text()
        # gpu_chains keys its library through gpucodegen.build_library (library_key)
        assert "source_digest(" in src or "gcg.build_library(" in src, mod
