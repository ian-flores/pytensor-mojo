"""The platform check of the build backend (_build_backend/pytensor_mojo_build.py).

Building from the sdist must stop with a clear message on machines the Mojo compiler does
not support, and go ahead on the three that it does.
"""
import importlib
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def backend(monkeypatch):
    # The backend imports maturin, which only the build environment has.
    monkeypatch.setitem(sys.modules, "maturin", types.ModuleType("maturin"))
    monkeypatch.syspath_prepend(str(ROOT / "_build_backend"))
    sys.modules.pop("pytensor_mojo_build", None)
    mod = importlib.import_module("pytensor_mojo_build")
    yield mod
    sys.modules.pop("pytensor_mojo_build", None)


def _machine(monkeypatch, mod, plat, machine, glibc=None, apple_silicon=False):
    monkeypatch.setattr(mod.sys, "platform", plat)
    monkeypatch.setattr(mod.platform, "machine", lambda: machine)
    monkeypatch.setattr(mod, "_glibc_version", lambda: glibc)
    monkeypatch.setattr(mod, "_apple_silicon_hardware", lambda: apple_silicon)


@pytest.mark.parametrize("plat,machine,glibc", [
    ("darwin", "arm64", None),
    ("linux", "x86_64", (2, 34)),
    ("linux", "aarch64", (2, 39)),
])
def test_supported(backend, monkeypatch, plat, machine, glibc):
    _machine(monkeypatch, backend, plat, machine, glibc)
    assert backend.unsupported_reason() is None
    backend._check_platform()


@pytest.mark.parametrize("plat,machine,glibc,detected", [
    ("darwin", "x86_64", None, "macOS"),
    ("linux", "x86_64", (2, 31), "glibc 2.31"),
    ("linux", "aarch64", None, "no glibc"),
    ("linux", "armv7l", (2, 36), "armv7l"),
    ("win32", "AMD64", None, "AMD64"),
])
def test_unsupported(backend, monkeypatch, plat, machine, glibc, detected):
    _machine(monkeypatch, backend, plat, machine, glibc)
    reason = backend.unsupported_reason()
    assert reason.startswith("pytensor-mojo needs macOS on Apple silicon (arm64)")
    assert detected in reason
    assert "https://ian-flores.github.io/pytensor-mojo/platforms/" in reason
    with pytest.raises(SystemExit, match="glibc 2.34 or newer"):
        backend._check_platform()
    with pytest.raises(SystemExit):
        backend.get_requires_for_build_wheel()
    monkeypatch.setenv("PYTENSOR_MOJO_SKIP_PLATFORM_CHECK", "1")
    backend._check_platform()


def test_rosetta_points_to_arm64_python(backend, monkeypatch):
    _machine(monkeypatch, backend, "darwin", "x86_64", apple_silicon=True)
    reason = backend.unsupported_reason()
    assert "Rosetta" in reason and "arm64 (native) Python" in reason


def test_sdist_hooks_are_not_checked(backend, monkeypatch):
    _machine(monkeypatch, backend, "win32", "AMD64")
    backend._maturin.get_requires_for_build_sdist = lambda config_settings=None: []
    assert backend.get_requires_for_build_sdist() == []


def test_glibc_version_parses_this_machine(backend):
    got = backend._glibc_version()
    if sys.platform.startswith("linux"):
        assert got is None or got >= (2, 17)
    else:
        assert got is None
