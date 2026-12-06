"""Scalar math for generated GPU kernels, in float32 or float64.

The CPU generator's math (``mojo_math``) is float64 SIMD code built on bit manipulation and, for
some functions, libm calls; neither carries over to a GPU kernel in float32. Kernels use the
functions below instead. Each is ``g_<name>(x: T) -> T`` with ``T`` the device float type.

Where ``std.math`` is right on both Apple and NVIDIA GPUs in both precisions the function is a
thin wrapper around it. The others are written here from functions that are: ``gpu/math_survey.py``
found that on NVIDIA in float64 ``sin``, ``cos``, ``asin`` and ``acos`` do not compile and ``tanh``
and ``log2`` are only accurate to 1e-7 and 1e-9 (issue #61). NVIDIA kernels are compiled with
value-changing floating-point optimizations ((1 + x) - 1 becomes x), so nothing here relies on
exact rounding tricks. ``std.math`` has no digamma, trigamma
or scaled erfc at all.

``source(dtype)`` returns the Mojo source; ``CALLS`` maps what the CPU generator emits in a
scalar loop body to the device function.
"""
from __future__ import annotations

import re

# function name -> device function (what gpu/math_survey.py checks)
NAMES = {n: f"g_{n}" for n in (
    "exp", "log", "log1p", "expm1", "sqrt", "lgamma", "gamma", "erf", "erfc", "erfcx", "psi", "trigamma",
    "tanh", "sin", "cos", "tan", "sinh", "cosh", "asin", "acos", "atan", "asinh", "acosh", "atanh",
    "log2", "log10", "exp2", "floor", "ceil", "trunc", "round", "rint", "log1mexp", "sign")}

# CPU prelude helper -> device function, for calls written ``helper[1](...)``
CALLS = {"sexp": "exp", "slog": "log", "slog1p": "g_log1p", "vexp": "exp", "sexpm1": "g_expm1",
         "slgamma": "g_lgamma", "vlgamma": "g_lgamma", "serf": "g_erf", "serfc": "g_erfc",
         "serfcx": "g_erfcx", "spsi": "g_psi", "vpsi": "g_psi", "strigamma": "g_trigamma",
         "vpow": "g_pow", "stanh": "g_tanh", "vlog1mexp": "g_log1mexp", "vsign": "g_sign", "_isnan": "g_isnan"}
# libm functions the CPU generator calls by name: vlibm1["tanh", 1](x)
LIBM = {"tgamma": "g_gamma", "atan2": "g_atan2",
        **{n: f"g_{n}" for n in ("exp2", "floor", "ceil", "log2", "log10", "tanh", "cos", "sin", "tan", "sinh",
                                 "cosh", "asin", "acos", "atan", "asinh", "acosh", "atanh", "rint", "round",
                                 "trunc", "expm1", "lgamma", "erf", "erfc")}}


class NoDeviceFunction(Exception):
    pass


def rewrite_calls(line: str, prelude: set) -> str:
    """Replace the CPU helpers called in a scalar loop-body line by device functions."""
    def libm(m):
        if m.group(2) not in LIBM:
            raise NoDeviceFunction(m.group(2))
        return LIBM[m.group(2)] + "("
    line = re.sub(r'\bvlibm([12])\["(\w+)", 1\]\(', libm, line)
    for cpu, dev in CALLS.items():
        line = re.sub(rf"\b{cpu}\[1\]\(", f"{dev}(", line)
    for name in re.findall(r"\b[A-Za-z_]\w*\b", line):
        if name in prelude and not name.startswith("g_"):
            raise NoDeviceFunction(name)
    return line


_STD = ("log10", "sqrt", "lgamma", "gamma", "erf", "erfc", "tan", "sinh", "cosh", "atan", "floor", "ceil")

_SRC = r'''
import std.math as _gm

comptime G_PI = T(3.141592653589793238462643383279502884)
comptime G_HALF_PI = T(1.570796326794896619231321691639751442)
comptime G_LN2 = T(0.693147180559945309417232121458176568)
comptime G_TWO_OVER_PI = T(0.636619772367581343075535053490057448)
comptime G_INV_SQRT_PI = T(0.564189583547756286948079451560772586)
comptime G_NAN = T(0.0) / T(0.0)
comptime G_INF = T(1.0) / T(0.0)


@always_inline
def g_exp(x: T) -> T:
    return _gm.exp(x)


@always_inline
def g_log(x: T) -> T:
    return _gm.log(x)


@always_inline
def g_log1p(x: T) -> T:
    return _gm.log1p(x)


@always_inline
def g_expm1(x: T) -> T:
    return _gm.expm1(x)

__STD__

@always_inline
def g_isnan(x: T) -> SIMD[DType.bool, 1]:
    return x.ne(x)


@always_inline
def g_sign(x: T) -> T:
    if x > T(0):
        return T(1)
    if x < T(0):
        return T(-1)
    return x


@always_inline
def g_trunc(x: T) -> T:
    return _gm.floor(x) if x >= T(0) else _gm.ceil(x)


@always_inline
def g_round(x: T) -> T:
    # halves away from zero, as C round
    return _gm.floor(x + T(0.5)) if x >= T(0) else _gm.ceil(x - T(0.5))


@always_inline
def g_rint(x: T) -> T:
    # halves to even
    var r = _gm.floor(x + T(0.5))
    if r - x == T(0.5) and r - T(2) * _gm.floor(r * T(0.5)) != T(0):
        r -= T(1)
    return r


@always_inline
def g_log2(x: T) -> T:
    return _gm.log(x) * T(1.442695040888963407359924681001892137)


@always_inline
def g_exp2(x: T) -> T:
    return _gm.exp(x * G_LN2)


@always_inline
def g_tanh(x: T) -> T:
    var e = _gm.expm1(T(-2) * abs(x))
    var r = -e / (e + T(2))
    return r if x >= T(0) else -r


@always_inline
def g_log1mexp(x: T) -> T:
    # log(1 - exp(x)) for x <= 0 (Maechler 2012)
    if x > -G_LN2:
        return _gm.log(-_gm.expm1(x))
    return g_log1p(-_gm.exp(x))


@always_inline
def g_pow(x: T, y: T) -> T:
    if y == T(0) or x == T(1):
        return T(1)
    if x > T(0):
        return _gm.exp(y * _gm.log(x))
    if x == T(0):
        return T(0) if y > T(0) else G_INF
    if x < T(0) and y == _gm.floor(y):
        var r = _gm.exp(y * _gm.log(-x))
        return r if y - T(2) * _gm.floor(y * T(0.5)) == T(0) else -r
    return G_NAN


@always_inline
def _g_sin_k(r: T) -> T:
    var z = r * r
    var p = T(-2.50507602534068634195e-08) + z * T(1.58969099521155010221e-10)
    p = T(2.75573137070700676789e-06) + z * p
    p = T(-1.98412698298579493134e-04) + z * p
    p = T(8.33333333332248946124e-03) + z * p
    p = T(-1.66666666666666324348e-01) + z * p
    return r + r * z * p


@always_inline
def _g_cos_k(r: T) -> T:
    var z = r * r
    var p = T(2.08757232129817482790e-09) + z * T(-1.13596475577881948265e-11)
    p = T(-2.75573143513906633035e-07) + z * p
    p = T(2.48015872894767294178e-05) + z * p
    p = T(-1.38888888888741095749e-03) + z * p
    p = T(4.16666666666666019037e-02) + z * p
    return T(1) - (T(0.5) * z - z * z * p)


@always_inline
def _g_sincos(x: T, shift: Int) -> T:
    # x = k pi/2 + r with |r| <= pi/4, pi/2 subtracted in three parts (Cody and Waite)
    var k = _gm.floor(x * G_TWO_OVER_PI + T(0.5))
    var r = ((x - k * T(__P1__)) - k * T(__P2__)) - k * T(__P3__)
    var q = (Int(k) + shift) & 3
    if q == 0:
        return _g_sin_k(r)
    if q == 1:
        return _g_cos_k(r)
    if q == 2:
        return -_g_sin_k(r)
    return -_g_cos_k(r)


@always_inline
def g_sin(x: T) -> T:
    return _g_sincos(x, 0)


@always_inline
def g_cos(x: T) -> T:
    return _g_sincos(x, 1)


@always_inline
def g_asin(x: T) -> T:
    return _gm.atan(x / _gm.sqrt((T(1) - x) * (T(1) + x))) if abs(x) < T(1) else (G_HALF_PI * x if abs(x) == T(1) else G_NAN)


@always_inline
def g_acos(x: T) -> T:
    if x == T(-1):
        return G_PI
    return T(2) * _gm.atan(_gm.sqrt((T(1) - x) / (T(1) + x)))


@always_inline
def g_atan2(y: T, x: T) -> T:
    if x > T(0):
        return _gm.atan(y / x)
    if x < T(0):
        return _gm.atan(y / x) + (G_PI if y >= T(0) else -G_PI)
    if y > T(0):
        return G_HALF_PI
    if y < T(0):
        return -G_HALF_PI
    return y + x


@always_inline
def g_asinh(x: T) -> T:
    var a = abs(x)
    var r = g_log1p(a + a * a / (T(1) + _gm.sqrt(T(1) + a * a)))
    return r if x >= T(0) else -r


@always_inline
def g_acosh(x: T) -> T:
    var t = x - T(1)
    return g_log1p(t + _gm.sqrt(T(2) * t + t * t))


@always_inline
def g_atanh(x: T) -> T:
    return T(0.5) * g_log1p(T(2) * x / (T(1) - x))


@always_inline
def g_psi(x0: T) -> T:
    # digamma: recurrence up to 10, then the asymptotic series through B14; reflection below 0
    var x = x0
    var r = T(0)
    if x <= T(0):
        if x == _gm.floor(x):
            return G_NAN
        r = -G_PI * g_cos(G_PI * x) / g_sin(G_PI * x)
        x = T(1) - x
    while x < T(10):
        r -= T(1) / x
        x += T(1)
    var i = T(1) / x
    var z = i * i
    var s = T(0.021092796092796094) - z * T(0.08333333333333333)
    s = T(0.007575757575757576) - z * s
    s = T(0.004166666666666667) - z * s
    s = T(0.003968253968253968) - z * s
    s = T(0.008333333333333333) - z * s
    s = T(0.08333333333333333) - z * s
    return r + _gm.log(x) - T(0.5) * i - z * s


@always_inline
def g_trigamma(x0: T) -> T:
    var x = x0
    var r = T(0)
    var sgn = T(1)
    if x <= T(0):
        if x == _gm.floor(x):
            return G_INF
        var sn = g_sin(G_PI * x)
        r = G_PI * G_PI / (sn * sn)
        sgn = T(-1)
        x = T(1) - x
    var acc = T(0)
    while x < T(10):
        acc += T(1) / (x * x)
        x += T(1)
    var i = T(1) / x
    var z = i * i
    var s = T(0.2531135531135531) - z * T(1.1666666666666667)
    s = T(0.07575757575757576) - z * s
    s = T(0.03333333333333333) - z * s
    s = T(0.023809523809523808) - z * s
    s = T(0.03333333333333333) - z * s
    s = T(0.16666666666666666) - z * s
    return r + sgn * (acc + i * (T(1) + T(0.5) * i + z * s))


@always_inline
def g_erfcx(x: T) -> T:
    # exp(x^2) erfc(x): directly while neither factor leaves the range, the asymptotic series above
    if x < T(__ERFCX_T__):
        return _gm.exp(x * x) * _gm.erfc(x)
    var z = T(0.5) / (x * x)
    var s = T(1)
    var term = T(1)
    for k in range(1, 13):
        term *= -T(2 * k - 1) * z
        s += term
    return s * G_INV_SQRT_PI / x
'''


def source(dtype: str) -> str:
    """Mojo source of the device math functions for ``float32`` or ``float64``."""
    T = {"float32": "Float32", "float64": "Float64"}[dtype]
    std = "".join(f"\n@always_inline\ndef g_{n}(x: T) -> T:\n    return _gm.{n}(x)\n\n" for n in _STD)
    # pi/2 in three parts whose leading part has few enough bits for k * P1 to be exact
    parts = {"float64": ("1.57079632673412561417e+00", "6.07710050630396597660e-11", "2.02226624879595063154e-21"),
             "float32": ("1.5707855225e+00", "1.0804273188e-05", "6.0770999344e-11")}[dtype]
    s = _SRC.replace("__STD__", std).replace("__ERFCX_T__", {"float64": "10.0", "float32": "5.0"}[dtype])
    for tag, v in zip(("__P1__", "__P2__", "__P3__"), parts):
        s = s.replace(tag, v)
    return f"comptime T = {T}\n" + s
