"""Time warm MOJO_ND calls with a runtime-sized positive definite matrix."""

import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pytensor
import pytensor.tensor as pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytensor_mojo.ndlinker import MOJO_ND


def main():
    x = pt.dmatrix("x")
    factor = pytensor.function([x], pt.linalg.cholesky(x), mode=MOJO_ND)
    rng = np.random.default_rng(42)
    print("n,median_us,min_us,max_us")
    for n in (40, 128, 256, 512):
        a = rng.normal(size=(n, n))
        a = a @ a.T / n + np.eye(n)
        np.testing.assert_allclose(factor(a), np.linalg.cholesky(a), atol=1e-12, rtol=1e-12)
        times = []
        for _ in range(7):
            calls = 0
            start = perf_counter_ns()
            while (elapsed := perf_counter_ns() - start) < 100_000_000:
                factor(a)
                calls += 1
            times.append(elapsed / calls / 1e3)
        print(f"{n},{median(times):.2f},{min(times):.2f},{max(times):.2f}", flush=True)


if __name__ == "__main__":
    main()
