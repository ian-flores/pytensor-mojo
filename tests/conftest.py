"""The ``target`` fixture of the GPU kernel tests: where a parametrised case runs.

``gpu``: on this machine's GPU through the test module's own ``gpu`` fixture, which skips where
there is none; float64 also skips on Apple GPUs, which have no float64. ``cpu``: the same
generated kernels built with ``target="cpu"`` (``gpucodegen.TARGETS``), run as a loop over the
threads on the CPU; needs only ``mojo``, so it runs in CI. Case ids name the target
(``float64-gpu``, ``float64-cpu_target``), so a test log tells which one ran.
"""
import sys

import pytest


@pytest.fixture
def target(request):
    t = request.param
    if t == "gpu":
        request.getfixturevalue("gpu")
        if sys.platform == "darwin" and getattr(request.node, "callspec", None) \
                and request.node.callspec.params.get("dtype") == "float64":
            pytest.skip("Apple GPUs have no float64 (the float64-cpu_target case runs these kernels on the CPU)")
    elif t == "cpu":
        from pytensor_mojo._paths import find_mojo
        try:
            find_mojo()
        except FileNotFoundError as e:
            pytest.skip(str(e))
    else:
        raise ValueError(t)
    return t
