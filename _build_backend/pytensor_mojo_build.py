"""PEP 517 build backend for pytensor-mojo: maturin, after a platform check.

pyproject.toml names this module as the build backend (backend-path = ["_build_backend"]).
Every hook is maturin's. The hooks that build a wheel (or an editable install) first check
that this machine can run the Mojo compiler; if it cannot, the build stops at once with a
message that says why and points to the Docker route, instead of compiling the Rust sampler
and then failing to install mojo-compiler, which has no wheel for the platform.

Building the sdist is not checked: any machine can make one.

Set PYTENSOR_MOJO_SKIP_PLATFORM_CHECK=1 to build anyway (for example on a platform Modular
has added since this release).
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys

import maturin as _maturin

DOCS_URL = "https://ian-flores.github.io/pytensor-mojo/platforms/"
MIN_GLIBC = (2, 34)


def _glibc_version() -> tuple[int, int] | None:
    """The running glibc as (major, minor), or None (musl, or no glibc found)."""
    try:
        value = os.confstr("CS_GNU_LIBC_VERSION")  # "glibc 2.36"
    except (AttributeError, ValueError, OSError):
        value = None
    if value and value.startswith("glibc "):
        version = value.split()[1]
    else:
        lib, version = platform.libc_ver()
        if lib != "glibc":
            return None
    try:
        major, minor = version.split(".")[:2]
        return int(major), int(minor)
    except ValueError:
        return None


def _apple_silicon_hardware() -> bool:
    """True on an Apple silicon Mac, even when this Python runs under Rosetta."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.optional.arm64"], check=False, capture_output=True,
                             text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.stdout.strip() == "1"


def unsupported_reason() -> str | None:
    """None when this machine can run pytensor-mojo, else the error message."""
    shown = platform.machine() or "unknown machine"
    machine = shown.lower()
    bits = "64-bit" if sys.maxsize > 2**32 else "32-bit"
    hint = ""
    if sys.platform == "darwin":
        detected = f"macOS {platform.mac_ver()[0] or '?'} on {shown}, {bits} Python"
        if machine == "arm64" and bits == "64-bit":
            return None
        if machine == "x86_64" and _apple_silicon_hardware():
            detected += " (an x86-64 Python running under Rosetta on an Apple silicon Mac)"
            hint = (" This Mac is supported: install an arm64 (native) Python, for example"
                    " from python.org or with `uv python install`, and run pip with it.")
    elif sys.platform.startswith("linux"):
        glibc = _glibc_version()
        libc = f"glibc {glibc[0]}.{glibc[1]}" if glibc else "no glibc (musl or another libc)"
        detected = f"Linux on {shown} with {libc}, {bits} Python"
        if (machine in ("x86_64", "amd64", "aarch64", "arm64") and bits == "64-bit"
                and glibc is not None and glibc >= MIN_GLIBC):
            return None
    else:
        detected = f"{platform.system() or sys.platform} on {shown}, {bits} Python"
    return (
        "pytensor-mojo needs macOS on Apple silicon (arm64) or Linux x86-64/arm64 with glibc "
        "2.34 or newer, because it runs the Mojo compiler, which Modular only ships for those "
        f"platforms. Detected: {detected}.{hint} On other machines, run it in Docker: {DOCS_URL}"
    )


def _check_platform() -> None:
    if os.environ.get("PYTENSOR_MOJO_SKIP_PLATFORM_CHECK") == "1":
        return
    reason = unsupported_reason()
    if reason is not None:
        # SystemExit, not an exception: the frontend shows this text without a traceback.
        raise SystemExit("\nerror: " + reason + "\n")


# --- the hooks: maturin's, checked where they lead to a wheel ---------------------------

def get_requires_for_build_sdist(config_settings=None):
    return _maturin.get_requires_for_build_sdist(config_settings)


def build_sdist(sdist_directory, config_settings=None):
    return _maturin.build_sdist(sdist_directory, config_settings)


def get_requires_for_build_wheel(config_settings=None):
    _check_platform()
    return _maturin.get_requires_for_build_wheel(config_settings)


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    _check_platform()
    return _maturin.prepare_metadata_for_build_wheel(metadata_directory, config_settings)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _check_platform()
    return _maturin.build_wheel(wheel_directory, config_settings, metadata_directory)


def get_requires_for_build_editable(config_settings=None):
    _check_platform()
    return _maturin.get_requires_for_build_editable(config_settings)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    _check_platform()
    return _maturin.build_editable(wheel_directory, config_settings, metadata_directory)


# maturin has no prepare_metadata_for_build_editable (an optional hook), so neither do we.
