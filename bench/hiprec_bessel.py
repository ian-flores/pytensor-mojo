"""Decimal references for the Bessel J, Y and K functions (issue #19), independent of SciPy.

Kept apart from bench/hiprec_ref.py (Bessel I lives there). All functions return Decimal values
accurate to at least 40 significant digits (absolute, relative to the envelope sqrt(2 / (pi x)),
for J and Y beyond their first zeros):

* J_n(x), integer n >= 0: the Taylor series sum (-y)^k / (k! (k + n)!) (x/2)^n, y = x^2 / 4,
  carried with enough extra digits to absorb its cancellation (the terms peak near e^x); for
  large x Hankel's asymptotic expansion, used only where its smallest term is below 1e-48.
* Y_0, Y_1 (for fitting the large-x kernels only): their logarithmic series (A&S 9.1.13, 9.1.11).
* exp(x) K_v(x): for integer v, the logarithmic series of K_0, K_1 (A&S 9.6.13, 9.6.11) below
  the asymptotic range, the asymptotic expansion above it, and the (stable) upward recurrence
  K_{n+1} = K_{n-1} + (2n / x) K_n; for half-integer v the finite closed form
  sqrt(pi / (2x)) sum_k (m + k)! / (k! (m - k)! (2x)^k), m = |v| - 1/2.

Arguments of cos / sin are reduced with 500 digits of pi, so x up to 1e300 is exact.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from functools import lru_cache

_EULER = Decimal("0.57721566490153286060651209008240243104215933593992359880576723488486772677766467"
                 "0936947063291746749514631447249807082480960504014486542836224173997644923536253500")


@lru_cache(maxsize=None)
def pi_D(prec: int = 520) -> Decimal:
    """pi to ``prec`` digits (Machin's formula)."""
    with localcontext() as ctx:
        ctx.prec = prec + 10

        def atan_inv(m):
            x = Decimal(1) / m
            x2 = x * x
            s, term, k = Decimal(0), x, 0
            eps = Decimal(10) ** -(prec + 8)
            while abs(term) > eps:
                s += term / (2 * k + 1)
                term = -term * x2
                k += 1
            return s
        return +(16 * atan_inv(5) - 4 * atan_inv(239))


def _sincos_D(t: Decimal, prec: int):
    """sin(t), cos(t) for |t| <= ~4 by Taylor series at ``prec`` digits."""
    with localcontext() as ctx:
        ctx.prec = prec
        s, c, ts, tc, n = Decimal(0), Decimal(0), t, Decimal(1), 0
        eps = Decimal(10) ** -(prec - 2)
        while abs(ts) > eps or abs(tc) > eps:
            s += ts
            c += tc
            ts *= -t * t / ((2 * n + 2) * (2 * n + 3))
            tc *= -t * t / ((2 * n + 1) * (2 * n + 2))
            n += 1
        return s, c


def sincos_shift_D(x: Decimal, quarter: int, prec: int = 60):
    """sin(chi), cos(chi) for chi = x - quarter * pi / 4, reduced exactly (x up to ~1e400)."""
    PI = pi_D()
    with localcontext() as ctx:
        ctx.prec = 515
        chi = x - quarter * PI / 4
        k = (chi / (2 * PI)).to_integral_value()
        r = chi - k * 2 * PI
    return _sincos_D(r, prec)


def _jn_taylor_D(n: int, d: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 55 + int(0.45 * float(d))
        y = d * d / 4
        term = (d / 2) ** n
        for j in range(1, n + 1):
            term /= j
        s, k = Decimal(0), 0
        tiny = Decimal(10) ** -(ctx.prec - 3)
        while True:
            s += term
            k += 1
            term = -term * y / (k * (k + n))
            if k > float(y) ** 0.5 and abs(term) <= abs(s) * tiny:
                return +s


def _hankel_PQ_D(n: int, d: Decimal):
    """Hankel's P, Q for order n at d, or None if the series does not reach 1e-48."""
    with localcontext() as ctx:
        ctx.prec = 60
        mu = 4 * n * n
        P, Q = Decimal(0), Decimal(0)
        term, k = Decimal(1), 0
        prev = None
        while True:
            if k % 4 == 0:
                P += term
            elif k % 4 == 1:
                Q += term
            elif k % 4 == 2:
                P -= term
            else:
                Q -= term
            k += 1
            nxt = term * (mu - (2 * k - 1) ** 2) / (k * 8 * d)
            if nxt == 0 or abs(nxt) < Decimal(10) ** -52:
                return P, Q
            if prev is not None and abs(nxt) > abs(term) and k > 2 * n + 2:
                return None
            prev, term = term, nxt


def jn_D(n: int, x: float) -> Decimal:
    """J_n(x) for integer n (any sign) and real x."""
    sign = 1
    if n < 0:
        n = -n
        sign = -1 if n % 2 else 1
    d = Decimal(x)
    if d < 0:
        d = d.copy_abs()          # exact (unary minus would round to the context precision)
        sign *= -1 if n % 2 else 1
    if d == 0:
        return Decimal(1 if n == 0 else 0)
    pq = _hankel_PQ_D(n, d) if d > 40 else None
    if pq is None:
        r = _jn_taylor_D(n, d)
    else:
        P, Q = pq
        s, c = sincos_shift_D(d, 2 * n + 1)
        with localcontext() as ctx:
            ctx.prec = 60
            r = (2 / (pi_D(60) * d)).sqrt() * (P * c - Q * s)
    return r if sign > 0 else r.copy_negate()     # (no rounding to the caller's context)


def _harm(k):
    return sum((Decimal(1) / j for j in range(1, k + 1)), Decimal(0))


def yn_D(n: int, x: float) -> Decimal:
    """Y_0, Y_1 for x > 0."""
    d = Decimal(x)
    pq = _hankel_PQ_D(n, d) if d > 40 else None
    if pq is not None:
        P, Q = pq
        s, c = sincos_shift_D(d, 2 * n + 1)
        with localcontext() as ctx:
            ctx.prec = 60
            return (2 / (pi_D(60) * d)).sqrt() * (P * s + Q * c)
    with localcontext() as ctx:
        ctx.prec = 60 + int(0.45 * float(d))
        PI = pi_D(ctx.prec)
        y = d * d / 4
        lnh = (d / 2).ln()
        tiny = Decimal(10) ** -(ctx.prec - 3)
        if n == 0:
            # Y0 = (2/pi) [(ln(x/2) + gamma) J0 + sum_{k>=1} (-1)^(k+1) H_k y^k / (k!)^2]
            s, t, H, k = Decimal(0), Decimal(1), Decimal(0), 0
            while True:
                k += 1
                t = -t * y / (k * k)
                H += Decimal(1) / k
                s -= H * t
                if k > float(y) ** 0.5 and abs(H * t) <= abs(s) * tiny:
                    break
            return 2 / PI * ((lnh + _EULER) * _jn_taylor_D(0, d) + s)
        # Y1 = -2/(pi x) + (2/pi) ln(x/2) J1 - (1/pi) sum_k (-1)^k (psi(k+1) + psi(k+2)) (x/2)^(2k+1) / (k! (k+1)!)
        s, t, k = Decimal(0), d / 2, 0
        H = Decimal(0)     # H_k
        while True:
            psi_sum = (H - _EULER) + (H + Decimal(1) / (k + 1) - _EULER)
            s += psi_sum * t
            k += 1
            H += Decimal(1) / k
            t = -t * y / (k * (k + 1))
            if k > float(y) ** 0.5 and abs(t) * 2 * (H + 1) <= abs(s) * tiny:
                break
        return -2 / (PI * d) + 2 / PI * lnh * _jn_taylor_D(1, d) - s / PI


def _i_taylor_D(n: int, d: Decimal, prec: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        y = d * d / 4
        term = (d / 2) ** n
        for j in range(1, n + 1):
            term /= j
        s, k = Decimal(0), 0
        tiny = Decimal(10) ** -(prec - 3)
        while True:
            s += term
            k += 1
            term = term * y / (k * (k + n))
            if term <= s * tiny:
                return s


def _kve_asym_D(v2: int, d: Decimal):
    """exp(d) K_v(d), v = v2 / 2, by the asymptotic series, or None if it does not reach 1e-48."""
    with localcontext() as ctx:
        ctx.prec = 60
        mu = Decimal(v2 * v2)          # 4 v^2
        s, term, k = Decimal(0), Decimal(1), 0
        while True:
            s += term
            k += 1
            nxt = term * (mu - (2 * k - 1) ** 2) / (k * 8 * d)
            if nxt == 0 or abs(nxt) < s * Decimal(10) ** -52:
                return s * (pi_D(60) / (2 * d)).sqrt()
            if abs(nxt) > abs(term) and k > abs(v2) + 2:
                return None
            term = nxt


def _k01e_series_D(n: int, d: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60 + int(0.9 * float(d))
        y = d * d / 4
        lnh = (d / 2).ln()
        tiny = Decimal(10) ** -(ctx.prec - 3)
        if n == 0:
            s, t, H, k = Decimal(0), Decimal(1), Decimal(0), 0
            while True:
                k += 1
                t = t * y / (k * k)
                H += Decimal(1) / k
                s += H * t
                if H * t <= s * tiny:
                    break
            r = -(lnh + _EULER) * _i_taylor_D(0, d, ctx.prec) + s
        else:
            s, t, k, H = Decimal(0), Decimal(1), 0, Decimal(0)
            while True:
                s += ((H - _EULER) + (H + Decimal(1) / (k + 1) - _EULER)) * t
                k += 1
                H += Decimal(1) / k
                t = t * y / (k * (k + 1))
                if t * 2 * (H + 1) <= abs(s) * tiny:
                    break
            r = 1 / d + lnh * _i_taylor_D(1, d, ctx.prec) - d / 4 * s
        return r * d.exp()


def kve_D(v: float, x: float) -> Decimal:
    """exp(x) K_v(x) for x > 0 and v an integer or half-integer (K_-v = K_v)."""
    v2 = int(round(2 * abs(v)))
    assert v2 == 2 * abs(v), v
    d = Decimal(x)
    if v2 % 2:                                  # half-integer: finite closed form
        m = (v2 - 1) // 2
        with localcontext() as ctx:
            ctx.prec = 60
            t = 1 / (2 * d)
            s, a = Decimal(0), Decimal(1)        # a_k = (m + k)! / (k! (m - k)!)
            for k in range(m + 1):
                s += a * t ** k
                a = a * (m + k + 1) * (m - k) / (k + 1)
            return s * (pi_D(60) / (2 * d)).sqrt()
    n = v2 // 2
    if n <= 1:
        r = _kve_asym_D(2 * n, d) if d > 30 else None
        return r if r is not None else _k01e_series_D(n, d)
    with localcontext() as ctx:
        ctx.prec = 60
        km, k = kve_D(0, x), kve_D(1, x)
        for j in range(1, n):
            km, k = k, km + 2 * j / d * k
        return k
