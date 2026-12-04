"""Bessel J and K functions for generated Mojo code (issue #19).

Spliced into the prelude by ``mojo_math.prelude()``; coefficients come from
``_bessel_jk_coefs.py`` (bench/fit_bessel_jk.py).

* ``sj0[w](x)``, ``sj1[w](x)`` (vectorized): the Taylor series for |x| <= 1; to |x| = 8 the zeros are factored out,
  J0(x) = prod_k (x^2 - j0k^2) R0(x^2 / 64) over the first five zeros (likewise J1 with an
  extra factor x), each factor formed from a double-double j^2 with one FMA, so J0 and J1 keep
  their relative accuracy next to the zeros. Above 8, Hankel's form
  J_n(x) = ((P_n + Q_n) cos x +- (P_n - Q_n) sin x) / sqrt(pi x) with P_n, Q_n fitted in 8 / x;
  cos and sin are libm per lane. Beyond 8 the error is bounded relative to the envelope
  sqrt(2 / (pi x)), not to J itself (as in SciPy / Cephes): next to the zeros there the
  relative error grows.
* ``sjv[w](v, x)``: J_n for a constant integer order |n| <= JV_MAX_ORDER (checked by the code
  generator). n = 0, +-1 use the kernels above; other orders run per lane: the power series
  for |x| <= 2, upward recurrence from J0, J1 for |x| >= |n|, and in between the continued
  fraction for J_{n-1} / J_n (its length found by modified Lentz, then summed from the tail),
  backward recurrence and normalization by J0 or J1, whichever is larger (Cephes ``jn``). The
  recurrences cost accuracy in proportion to the order: up to ~30 ulp at |n| = 50 next to the
  turning point x = |n| (SciPy: ~400 ulp there). J_-n = (-1)^n J_n, J_n(-x) = (-1)^n J_n(x).
* ``skve0[w](x)``, ``skve1[w](x)`` = exp(x) K_0(x), exp(x) K_1(x) (vectorized): the logarithmic
  series (A&S 9.6.13, 9.6.11) with I0, I1 from the Bessel I Taylor kernels for x <= 1, and
  sqrt(x) exp(x) K_n(x) as fitted polynomials in (x - 1) / 3 on (1, 4] and in 4 / x above.
* ``skve[w](v, x)``: exp(x) K_v(x) for a constant order v that is an integer or a half-integer,
  |v| <= KV_MAX_ORDER, by the upward recurrence K_{u+1} = K_{u-1} + (2u / x) K_u (stable: all
  terms positive) from K0e, K1e or from K_1/2 e = sqrt(pi / 2x), K_3/2 e = (1 + 1/x) K_1/2 e.
  Each step rounds, so the error grows with the order (about 0.5 ulp per unit of order).

Edge values follow SciPy: J_n(+-inf) = 0, K_v(0) = inf, K_v(x < 0) = NaN, K_v(inf) = 0.
"""
from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from math import factorial

from . import _bessel_jk_coefs as C

JV_MAX_ORDER = 50
KV_MAX_ORDER = 50
_EULER = Decimal("0.5772156649015328606065120900824024310421593359399235988057672348848677")
_J_TAYLOR_TERMS = 12   # J0, J1 Taylor terms for |x| <= 1 (y <= 1/4; term 12 < 1e-30)
_SMALL_TERMS = 12      # series terms in y = x^2/4 <= 1/4 for K0, K1 (term 12 < 1e-30 relative)


def _horner(var, coefs, acc="acc", indent="    "):
    lines = [f"{indent}var {acc} = F({float(coefs[-1])!r})"]
    lines += [f"{indent}{acc} = {var}.fma({acc}, F({float(c)!r}))" for c in reversed(coefs[:-1])]
    return lines


def _poly(name, coefs, doc):
    return ["", "", "@always_inline",
            f"def {name}[w: Int](v: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:",
            f"    # {doc}",
            "    comptime F = SIMD[DType.float64, w]",
            *_horner("v", coefs),
            "    return acc"]


def _k_series_coefs():
    """S0(y) = sum psi(k+1) y^k / (k!)^2 and S1(y) = sum (psi(k+1) + psi(k+2)) y^k / (k! (k+1)!)."""
    with localcontext() as ctx:
        ctx.prec = 50
        H = [Decimal(0)]
        for k in range(1, _SMALL_TERMS + 2):
            H.append(H[-1] + Decimal(1) / k)
        s0 = [(H[k] - _EULER) / (factorial(k) ** 2) for k in range(_SMALL_TERMS)]
        s1 = [(H[k] + H[k + 1] - 2 * _EULER) / (factorial(k) * factorial(k + 1)) for k in range(_SMALL_TERMS)]
    return s0, s1


def _zero_factors(n):
    """Mojo lines multiplying p by s^2 - j^2 over the factored zeros j of J_n: j^2 = hi + lo, and
    fma(s, s, -hi) rounds once, so each factor keeps its relative accuracy next to its zero."""
    out = []
    k = 1
    while hasattr(C, f"J{n}_Z{k}"):
        hi, lo = getattr(C, f"J{n}_Z{k}")
        out.append(f"        p = p * (s.fma(s, F({-hi!r})) - F({lo!r}))")
        k += 1
    return out


def _j_src(n):
    T = float(C.BESSEL_JT)
    big = ("((P + Q) * c + (P - Q) * sn)" if n == 0 else "((P + Q) * sn + (Q - P) * c)")
    sign = ["    res = (_bitcast[DType.int64, w](x).lt(SIMD[DType.int64, w](0))).select(-res, res)"] if n else []
    taylor = [float(Fraction((-1) ** k, factorial(k) * factorial(k + n))) for k in range(_J_TAYLOR_TERMS)]
    return [*_poly(f"_bj{n}_t", taylor, f"J{n}(x) / (x/2)^{n} for |x| <= 1: Taylor series in y = x^2 / 4"),
            "", "", "@always_inline",
            f"def sj{n}[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:",
            f"    # J{n}(x): Taylor series to 1, zeros factored out to {T}, Hankel's P, Q above (mojo_bessel.py)",
            "    comptime F = SIMD[DType.float64, w]",
            "    var a = abs(x)",
            "    var tiny = a.le(F(1))",
            f"    var small = a.gt(F(1)) & a.le(F({T}))",
            f"    var big = ~a.le(F({T}))",
            "    var res = F(0)",
            "    if tiny.reduce_or():",
            "        var s = tiny.select(a, F(0))",
            f"        res = tiny.select({'' if n == 0 else '(F(0.5) * s) * '}_bj{n}_t[w](F(0.25) * (s * s)), res)",
            "    if small.reduce_or():",
            "        var s = small.select(a, F(2))",
            f"        var p = {'F(1)' if n == 0 else 's'}",
            *_zero_factors(n),
            f"        res = small.select(p * _bj{n}_r[w]((s * s) * F({1 / T ** 2!r}) - F(0.5)), res)",
            "    if big.reduce_or():",
            f"        var b = big.select(a, F({2 * T!r}))",
            f"        var v = F({T!r}) / b - F(0.5)",
            f"        var P = _bj{n}_p[w](v)",
            f"        var Q = _bj{n}_q[w](v)",
            '        var c = vlibm1["cos", w](b)',
            '        var sn = vlibm1["sin", w](b)',
            f"        var r = {big} * (F({1 / math.sqrt(math.pi)!r}) / sqrt(b))",
            "        res = big.select(b.eq(F(POS_INF)).select(F(0), r), res)",
            *sign,
            "    return _isnan[w](x).select(x, res)"]


def _k_src(n, coefs):
    TK = float(C.BESSEL_KT)
    if n == 0:
        small = ["        var k = (-lnh).fma(_bessel_taylor0[w](s), _bk0_s[w](y))"]
    else:
        small = ["        var k = lnh.fma(_bessel_taylor1[w](s), F(1) / s) - (F(0.25) * s) * _bk1_s[w](y)"]
    return [*_poly(f"_bk{n}_s", coefs, f"series part of K{n} in y = x^2 / 4 (exact coefficients, mojo_bessel.py)"),
            "", "", "@always_inline",
            f"def skve{n}[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:",
            f"    # exp(x) K{n}(x): series for x <= 1, fitted sqrt(x) exp(x) K{n} on (1, {TK}] and above",
            "    comptime F = SIMD[DType.float64, w]",
            "    var small = x.le(F(1)) & x.gt(F(0))",
            f"    var mid = x.gt(F(1)) & x.le(F({TK!r}))",
            f"    var big = x.gt(F({TK!r}))",
            "    var res = x.eq(F(0)).select(F(POS_INF), F(NAN))",
            "    if small.reduce_or():",
            "        var s = small.select(x, F(0.5))",
            "        var y = F(0.25) * (s * s)",
            "        var lnh = slog[w](F(0.5) * s)",
            *small,
            "        res = small.select(k * sexp[w](s), res)",
            "    if mid.reduce_or():",
            "        var m = mid.select(x, F(2))",
            f"        res = mid.select(_bk{n}_m[w]((m - F(1)) * F({1 / (TK - 1)!r}) - F(0.5)) / sqrt(m), res)",
            "    if big.reduce_or():",
            f"        var b = big.select(x, F({2 * TK!r}))",
            f"        res = big.select(_bk{n}_g[w](F({TK!r}) / b - F(0.5)) / sqrt(b), res)",
            "    return res"]


_TAIL = r'''

def _jn_lane(n0: Int, x: Float64) -> Float64:
    # J_n(x) for integer |n| >= 2 (pytensor_mojo/mojo_bessel.py)
    var n = n0
    var sgn = Float64(1)
    if n < 0:
        n = -n
        if n % 2 == 1:
            sgn = -sgn
    var a = x
    if x < 0.0:
        a = -x
        if n % 2 == 1:
            sgn = -sgn
    if a != a:
        return x
    if a == 0.0:
        return sgn * 0.0
    if a == POS_INF:
        return 0.0
    if a <= 2.0:
        # (a/2)^n / n! * sum_k (-y)^k / (k! (n+1)_k), y = a^2/4 <= 1
        var h = 0.5 * a
        var t = external_call["pow", Float64](h, Float64(n)) / external_call["tgamma", Float64](Float64(n + 1))
        var y = h * h
        var term = Float64(1)
        var s = Float64(1)
        var k = 1
        while k < 60:
            term = -term * y / Float64(k * (n + k))
            s += term
            if abs(term) <= 1e-17 * abs(s):
                break
            k += 1
        return sgn * (t * s)
    if a >= Float64(n):
        # upward recurrence J_{k+1} = (2k / a) J_k - J_{k-1}, stable for k < a
        var jm = sj0[1](SIMD[DType.float64, 1](a))[0]
        var j = sj1[1](SIMD[DType.float64, 1](a))[0]
        for k in range(1, n):
            var jp = (Float64(2 * k) / a) * j - jm
            jm = j
            j = jp
        return sgn * j
    # J_{n-1} / J_n = b_0 - 1/(b_1 - 1/(b_2 - ...)), b_k = 2(n+k)/a. Modified Lentz finds how
    # many terms converge; the fraction is then summed from its tail (4 spare terms), which
    # rounds far less than Lentz's running product (measured 2 ulp against 10)
    var tiny = 1e-300
    var cc = Float64(2 * n) / a
    var dd = Float64(0)
    var k = 1
    while k < 100000:
        var b = Float64(2 * (n + k)) / a
        dd = b - dd
        if dd == 0.0:
            dd = tiny
        dd = 1.0 / dd
        cc = b - 1.0 / cc
        if cc == 0.0:
            cc = tiny
        var delta = cc * dd
        if abs(delta - 1.0) <= 2.3e-16:
            break
        k += 1
    var f = Float64(2 * (n + k + 4)) / a
    for j in range(k + 3, -1, -1):
        f = Float64(2 * (n + j)) / a - 1.0 / f
    # backward recurrence J_{k-1} = (2k / a) J_k - J_{k+1} from (J_n, J_{n-1}) ~ (1, f) down to J_0
    var pk = Float64(1)
    var pkm1 = f
    for kk in range(n - 1, 0, -1):
        var pkm2 = (Float64(2 * kk) / a) * pkm1 - pk
        pk = pkm1
        pkm1 = pkm2
    if abs(pk) > abs(pkm1):
        return sgn * (sj1[1](SIMD[DType.float64, 1](a))[0] / pk)
    return sgn * (sj0[1](SIMD[DType.float64, 1](a))[0] / pkm1)


@always_inline
def sjv[w: Int](v: SIMD[DType.float64, w], x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    # J_v(x) for a constant integer order v (checked by the code generator; all lanes share it)
    var n = Int(v[0])
    if n == 0:
        return sj0[w](x)
    if n == 1:
        return sj1[w](x)
    if n == -1:
        return -sj1[w](x)
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _jn_lane(n, x[l])
    return r


@always_inline
def skve[w: Int](v: SIMD[DType.float64, w], x0: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    # exp(x) K_v(x) for a constant integer or half-integer order v (checked by the code generator):
    # upward recurrence K_{u+1} = K_{u-1} + (2u / x) K_u from K_0, K_1 or K_1/2, K_3/2
    comptime F = SIMD[DType.float64, w]
    var x = x0 + F(0)                                   # -0 -> +0 (K_v(-0) = inf, as SciPy)
    var n2 = Int(abs(v[0]) * 2.0)
    var k0: F
    var k1: F
    var u: Float64
    if n2 % 2 == 1:
        k0 = F(1.2533141373155003) / sqrt(x)             # sqrt(pi / 2x); NaN for x < 0, inf at 0
        if n2 == 1:
            return k0
        k1 = k0 + k0 / x                                # (1 + 1/x) sqrt(pi / 2x)
        u = 1.5
    else:
        k0 = skve0[w](x)
        if n2 == 0:
            return k0
        k1 = skve1[w](x)
        u = 1.0
    while 2.0 * u < Float64(n2):
        var k2 = (F(2.0 * u) / x).fma(k1, k0)
        k0 = k1
        k1 = k2
        u += 1.0
    return k1
'''


def source() -> str:
    s0, s1 = _k_series_coefs()
    out = ["", "# ---- Bessel J0, J1, Jv, K0e, K1e, Kve (pytensor_mojo/mojo_bessel.py) ----"]
    for n in (0, 1):
        out += _poly(f"_bj{n}_r", getattr(C, f"J{n}_R"), f"J{n}(x) / zero factors at t = x^2 / 64, v = t - 1/2")
        out += _poly(f"_bj{n}_p", getattr(C, f"J{n}_P"), f"Hankel P_{n} at t = 8 / x, v = t - 1/2")
        out += _poly(f"_bj{n}_q", getattr(C, f"J{n}_Q"), f"Hankel Q_{n} at t = 8 / x, v = t - 1/2")
        out += _j_src(n)
    for n, sc in ((0, s0), (1, s1)):
        out += _poly(f"_bk{n}_m", getattr(C, f"K{n}_M"), f"sqrt(x) exp(x) K{n}(x) at t = (x - 1) / 3, v = t - 1/2")
        out += _poly(f"_bk{n}_g", getattr(C, f"K{n}_G"), f"sqrt(x) exp(x) K{n}(x) at t = 4 / x, v = t - 1/2")
        out += _k_src(n, sc)
    return "\n".join(out) + "\n" + _TAIL
