"""Map cancellation in PyTensor's Grad2F1Loop (#94).

Run `pixi run python bench/hyp2f1_grad.py` for a summary, or pass --out FILE to
save the arguments, gradient errors and cancellation estimate for each point.
The grid excludes poles and terminating series. It is a diagnostic, not a
domain test for arbitrary inputs.
"""

import argparse
import json
import sys
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiprec_ref import hyp2f1_D


def reference(point):
    """Central differences of the 50-digit Pfaff reference, before float conversion."""
    with localcontext() as ctx:
        ctx.prec = 50
        h = Decimal("1e-15")
        result = []
        for i in range(3):
            left = list(map(Decimal, point))
            right = left.copy()
            left[i] -= h
            right[i] += h
            result.append(float((hyp2f1_D(*right) - hyp2f1_D(*left)) / (2 * h)))
    return np.array(result)


def absolute_sums(point):
    """Sum the magnitudes of the differentiated series terms, without cancellation.

    T_k = (a)_k (b)_k z^k / ((c)_k k!). Its d/da is T_k times the running
    sum of 1 / (a + j), j < k. Similarly for b and with opposite sign for c.
    """
    a, b, c, z = point
    term = 1.0
    da = db = dc = 0.0
    sa = sb = sc = 0.0
    for k in range(10000):
        da += 1 / (a + k)
        db += 1 / (b + k)
        dc -= 1 / (c + k)
        term *= z * (a + k) * (b + k) / ((c + k) * (k + 1))
        sa += abs(term * da)
        sb += abs(term * db)
        sc += abs(term * dc)
        if k > 32 and abs(term) < 1e-25:
            return np.array([sa, sb, sc])
    raise ArithmeticError(f"Series failed to converge at {point}")


def measure():
    import pytensor
    import pytensor.tensor as pt

    from pytensor_mojo.ndlinker import MOJO_ND

    ab = [(0.7, 1.2), (1.5, 2.5), (3.87, 3.11), (8.0, 7.0), (-2.2, 5.5)]
    cs = [1.3, -0.5, -3.3, -7.72]
    zs = [-0.97, -0.9, -0.878, -0.8, -0.7, -0.5, -0.3, 0.4, 0.8, 0.9]
    points = [(*pair, c, z) for pair, c, z in product(ab, cs, zs)]
    inputs = pt.dvectors("a", "b", "c", "z")
    grads = pytensor.grad(pt.hyp2f1(*inputs).sum(), inputs[:3])
    args = np.array(points).T
    outputs = {
        name: np.array(pytensor.function(inputs, grads, mode=mode)(*args)).T
        for name, mode in [("pytensor", None), ("mojo", MOJO_ND)]
    }
    rows = []
    for i, point in enumerate(points):
        ref = reference(point)
        scale = np.maximum(1, np.abs(ref))
        row = {
            "point": point,
            "reference": ref.tolist(),
            "amplification": (absolute_sums(point) / scale).tolist(),
        }
        for name, values in outputs.items():
            row[name] = values[i].tolist()
            row[name + "_error"] = float(np.max(np.abs(values[i] - ref) / scale))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = measure()
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("Counts with any scaled error above 1e-6, out of 20 per z")
    print("z       PyTensor  Mojo  worst PyTensor  worst Mojo  max amplification")
    for z in dict.fromkeys(row["point"][3] for row in rows):
        group = [row for row in rows if row["point"][3] == z]
        pt = np.array([row["pytensor_error"] for row in group])
        mj = np.array([row["mojo_error"] for row in group])
        amp = max(max(row["amplification"]) for row in group)
        print(
            f"{z:6.3f}  {(pt > 1e-6).sum():8}  {(mj > 1e-6).sum():4}"
            f"  {pt.max():14.2e}  {mj.max():10.2e}  {amp:17.2e}"
        )


if __name__ == "__main__":
    main()
