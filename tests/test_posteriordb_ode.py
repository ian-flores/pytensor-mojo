"""Exercise the initial RK4 step without a posteriordb checkout or a sampler."""

import sys
from pathlib import Path

import numpy as np
import pytensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.posteriordb.models import one_comp_mm_elim_abs  # noqa: E402


def test_rk4_input_at_initial_time():
    # With no elimination the integral is analytic. The initial state is zero
    # but its right-hand derivative is nonzero.
    times = np.array([0.5, 1.0, 1.5, 2.0])
    model = one_comp_mm_elim_abs(
        {"times": times, "t0": 0.0, "D": 30.0, "V": 2.0, "C_hat": np.ones_like(times)}
    )
    log_state = model["C_hat"].owner.inputs[-2]
    evaluate = pytensor.function(
        [model["k_a"], model["K_m"], model["V_m"]], log_state, mode="FAST_COMPILE"
    )
    for rate in (0.25, 0.5, 1.0):
        actual = np.exp(evaluate(rate, 1.0, 0.0))
        expected = -15.0 * np.expm1(-rate * times)
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=0)
