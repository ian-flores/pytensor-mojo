"""Fit the kernels of the vectorized J0, J1, K0e, K1e (pytensor_mojo/mojo_bessel.py, issue #19).

All fits are Chebyshev interpolants in a variable t in [0, 1], computed in Decimal against
bench/hiprec_bessel.py and written out in the power basis of v = t - 1/2 for Horner evaluation
(same scheme as bench/fit_bessel.py for I0e / I1e).

* J0, J1 for 1 < |x| <= 8 (the kernels use the Taylor series below 1), with the first five
  zeros (--zeros) factored out:
      J0(x) = prod_k (x^2 - j0k^2) R0(t),      t = x^2 / 64
      J1(x) = x prod_k (x^2 - j1k^2) R1(t)
  R0, R1 are entire and of one sign on [0, 8]; the squared zeros are written as double-double
  pairs and each factor is formed as fma(x, x, -hi) - lo, so it stays relatively accurate next
  to its zero. Factoring the zeros beyond 8 too keeps R0, R1 nearly flat: with only the first
  two, R0 falls 65-fold over the interval and its Horner evaluation loses up to 29 ulp (three
  zeros: 4.4 ulp, five: 1.5 ulp).
* J0, J1 for |x| > 8 from Hankel's modulus form
      J_n(x) = sqrt(2 / (pi x)) (P_n cos chi - Q_n sin chi),  chi = x - (2n + 1) pi / 4,
  with P_n, Q_n fitted in t = 8 / x (P_n = sqrt(pi x / 2) (J_n cos chi + Y_n sin chi),
  Q_n = sqrt(pi x / 2) (Y_n cos chi - J_n sin chi)).
* K0, K1: sqrt(x) exp(x) K_n(x) fitted in t = (x - 1) / 3 on [1, 4] and in t = 4 / x above.
  Below 1 the kernels use the logarithmic series, whose coefficients mojo_bessel.py generates
  exactly. (A single fit in 1 / x above 1 needs 38 terms with power-basis coefficients up to 4e3.)

Writes pytensor_mojo/_bessel_jk_coefs.py.
Usage: python bench/fit_bessel_jk.py [--n 64] [--zeros 5] [--keep 1e-19]
"""
import argparse
import math
import pathlib
import sys
from decimal import Decimal, getcontext, localcontext

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import hiprec_bessel as hb  # noqa: E402
import hiprec_ref as hp  # noqa: E402
from fit_psi import monomial_in_v  # noqa: E402

getcontext().prec = 60
TJ = Decimal(8)
TK = Decimal(4)      # K: series below 1, mid piece on [1, TK], t = TK / x above


def zero(n, guess):
    """n-th order Bessel J zero near ``guess`` by Newton's method (J0' = -J1, J1' = J0 - J1 / x)."""
    x = Decimal(guess)
    for _ in range(50):
        f = hb.jn_D(n, x)
        fp = -hb.jn_D(1, x) if n == 0 else hb.jn_D(0, x) - hb.jn_D(1, x) / x
        dx = f / fp
        x -= dx
        if abs(dx) < Decimal(10) ** -48:
            return x
    raise RuntimeError("zero did not converge")


def hilo(d):
    hi = float(d)
    return hi, float(d - Decimal(hi))


def cheb(f, n):
    nodes = []
    for k in range(n):
        _, ck = hp._sincos_pi(Decimal(2 * k + 1) / (2 * n))
        nodes.append((1 + ck) / 2)
    fv = [f(t) for t in nodes]
    cs = []
    for j in range(n):
        s = Decimal(0)
        for k in range(n):
            _, c = hp._sincos_pi(Decimal(j * (2 * k + 1)) / (2 * n))
            s += fv[k] * c
        cs.append(s * 2 / n)
    cs[0] /= 2
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--zeros", type=int, default=5, help="zeros of J0, J1 factored out of R0, R1")
    ap.add_argument("--keep", type=float, default=1e-19, help="drop trailing coefficients below this (relative)")
    a = ap.parse_args()
    z = {}
    for n in (0, 1):
        for k in range(1, a.zeros + 1):
            b = (k + n / 2 - 0.25) * math.pi          # McMahon's first guess
            z[(n, k)] = zero(n, b - (4 * n * n - 1) / (8 * b))
    PI = hb.pi_D(80)

    def R(n):
        def f(t):
            s = 64 * t
            x = s.sqrt()
            d = Decimal(1)
            for k in range(1, a.zeros + 1):
                d *= s - z[(n, k)] ** 2
            return hb.jn_D(n, x) / d if n == 0 else hb.jn_D(n, x) / (x * d)
        return f

    def PQ(n, which):
        def f(t):
            x = TJ / t
            s, c = hb.sincos_shift_D(x, 2 * n + 1)
            J, Y = hb.jn_D(n, x), hb.yn_D(n, x)
            with localcontext() as ctx:
                ctx.prec = 60
                m = (PI * x / 2).sqrt()
                return m * (J * c + Y * s) if which == "P" else m * (Y * c - J * s)
        return f

    def G(n):
        return lambda t: _g(n, TK / t)

    def M(n):
        return lambda t: _g(n, 1 + (TK - 1) * t)

    def _g(n, x):
        # sqrt(x) exp(x) K_n(x) at the exact Decimal node (kve_D rounds its argument to double)
        with localcontext() as ctx:
            ctx.prec = 60
            r = hb._kve_asym_D(2 * n, x) if x > 30 else None
            if r is None:
                r = hb._k01e_series_D(n, x)
            return x.sqrt() * r

    fits = {"J0_R": R(0), "J1_R": R(1), "J0_P": PQ(0, "P"), "J0_Q": PQ(0, "Q"),
            "J1_P": PQ(1, "P"), "J1_Q": PQ(1, "Q"), "K0_M": M(0), "K1_M": M(1), "K0_G": G(0), "K1_G": G(1)}
    out = []
    for name, f in fits.items():
        cs = cheb(f, a.n)
        scale = max(abs(c) for c in cs)
        keep = max(j for j, c in enumerate(cs) if abs(c) > Decimal(a.keep) * scale) + 1
        mono = monomial_in_v(cs[:keep])
        print(f"{name}: keep {keep} of {a.n}; |c_j|:", " ".join(f"{float(abs(c)):.0e}" for c in cs[::6]),
              f"; max |monomial| {float(max(abs(m) for m in mono)):.1e}")
        body = ",\n    ".join(repr(float(c)) for c in mono)
        out.append(f"{name} = [\n    {body},\n]\n")
    zs = "".join(f"J{n}_Z{k} = {hilo(z[(n, k)] ** 2)!r}\n" for (n, k) in z)
    path = ROOT / "pytensor_mojo" / "_bessel_jk_coefs.py"
    path.write_text(
        '"""Kernels of the vectorized J0, J1, K0e, K1e (pytensor_mojo/mojo_bessel.py).\n\n'
        'Each list holds the power-basis coefficients (v^k, v = t - 1/2) of a Chebyshev interpolant on\n'
        't in [0, 1]; Jn_Zk are the squared zeros j_{n,k}^2 as (hi, lo) double pairs. Generated by\n'
        'bench/fit_bessel_jk.py from Decimal references (bench/hiprec_bessel.py); do not edit.\n"""\n'
        f"BESSEL_JT = {float(TJ)!r}\nBESSEL_KT = {float(TK)!r}\n" + zs + "".join(out))
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
