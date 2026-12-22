"""Owen's T function and the Gauss hypergeometric function 2F1 for generated Mojo code (#21).

Per-lane scalar kernels (like ``vgammainc``), spliced into the prelude by ``mojo_math.prelude()``.
Both are based on SciPy's real-argument routines, with extra precision for 2F1
where cancellation can yield inaccurate or non-finite results in SciPy.

* ``vowens_t[w](h, a)`` = T(h, a): Patefield and Tandy's algorithm (J. Stat. Softw. 5(5),
  2000) as in SciPy's ``xsf::cephes::owens_t`` (from Boost): one of the series T1..T4, the
  13-point Gauss rule T5 or the closed form T6, picked by a table on (h, a) after reducing to
  h >= 0, 0 <= a <= 1 with T(h, a) = (Phi(h) + Phi(ah)) / 2 - Phi(h) Phi(ah) - T(ah, 1/a).
  erf / erfc are the vectorized ``serf`` / ``serfc`` kernels.
* ``vhyp2f1[w](a, b, c, z)`` = 2F1(a, b; c; z): Cephes ``hyp2f1`` (SciPy's real-argument
  routine): power series with the two-term recurrence in ``a`` for |a| >> |c|; Pfaff /
  Euler transformations for z < -1/2 and c - a - b <= -1; AMS 15.3.6 for z > 0.9 (the
  digamma expansion 15.3.10-12 when c - a - b is an integer); a recurrence on c to make
  c - a - b > 0; polynomial cases for non-positive integer a or b. z > 1 (outside the
  polynomial cases) and the poles at non-positive integer c give inf, as SciPy.
  Changes from Cephes (#84): when the transformations would lose digits, evaluate a
  compensated series in z or z / (z - 1) before rounding the transformed parameters.
  For z < -1 and negative c the fallbacks (``_hy_neg``, ``_hy_cneg``) choose among the
  ordinary series, 1/z transformation and Pfaff forms by estimated relative error.
"""
from __future__ import annotations

# Patefield-Tandy tables (SciPy xsf/cephes/owens_t.h)
_SEL = [0, 0, 1, 12, 12, 12, 12, 12, 12, 12, 12, 15, 15, 15, 8, 0, 1, 1,
        2, 2, 4, 4, 13, 13, 14, 14, 15, 15, 15, 8, 1, 1, 2, 2, 2, 4,
        4, 14, 14, 14, 14, 15, 15, 15, 9, 1, 1, 2, 4, 4, 4, 4, 6, 6,
        15, 15, 15, 15, 15, 9, 1, 2, 2, 4, 4, 5, 5, 7, 7, 16, 16, 16,
        11, 11, 10, 1, 2, 4, 4, 4, 5, 5, 7, 7, 16, 16, 16, 11, 11, 11,
        1, 2, 3, 3, 5, 5, 7, 7, 16, 16, 16, 16, 16, 11, 11, 1, 2, 3,
        3, 5, 5, 17, 17, 17, 17, 16, 16, 16, 11, 11]
_HRANGE = [0.02, 0.06, 0.09, 0.125, 0.26, 0.4, 0.6, 1.6, 1.7, 2.33, 2.4, 3.36, 3.4, 4.8]
_ARANGE = [0.025, 0.09, 0.15, 0.36, 0.5, 0.9, 0.99999]
_ORD = [2, 3, 4, 5, 7, 10, 12, 18, 10, 20, 30, 0, 4, 7, 8, 20, 0, 0]
_METH = [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 6]
_C = [1.0, -1.0, 1.0, -0.9999999999999998, 0.9999999999999839, -0.9999999999993063,
      0.9999999999797337, -0.9999999995749584, 0.9999999933226235, -0.9999999188923242,
      0.9999992195143483, -0.9999939351372067, 0.9999613559769055, -0.9997955636651394,
      0.9990927896296171, -0.9965938374119182, 0.9891001713838613, -0.9700785580406933,
      0.9291143868326319, -0.8542058695956156, 0.737965260330301, -0.585234698828374,
      0.4159977761456763, -0.25882108752419436, 0.13755358251638927, -0.060795276632595575,
      0.021633768329987153, -0.005934056934551867, 0.0011743414818332946,
      -0.0001489155613350369, 9.072354320794358e-06]
_PTS = [0.35082039676451715489E-02, 0.31279042338030753740E-01, 0.85266826283219451090E-01,
        0.16245071730812277011E+00, 0.25851196049125434828E+00, 0.36807553840697533536E+00,
        0.48501092905604697475E+00, 0.60277514152618576821E+00, 0.71477884217753226516E+00,
        0.81475510988760098605E+00, 0.89711029755948965867E+00, 0.95723808085944261843E+00,
        0.99178832974629703586E+00]
_WTS = [0.18831438115323502887E-01, 0.18567086243977649478E-01, 0.18042093461223385584E-01,
        0.17263829606398753364E-01, 0.16243219975989856730E-01, 0.14994592034116704829E-01,
        0.13535474469662088392E-01, 0.11886351605820165233E-01, 0.10070377242777431897E-01,
        0.81130545742299586629E-02, 0.60419009528470238773E-02, 0.38862217010742057883E-02,
        0.16793031084546090448E-02]
assert len(_SEL) == 120 and len(_C) == 31 and len(_PTS) == len(_WTS) == 13

SRC = r'''
# ---- Issue #21: Owen's T and Gauss 2F1 (pytensor_mojo/mojo_owens_hyp.py) ----
comptime _OT_TWOPI = 6.283185307179586
comptime _OT_SQRT2 = 1.4142135623730951
comptime _OT_SQRT2PI = 2.5066282746310002
comptime _OT_SEL = SIMD[DType.int32, 128](__SEL__)
comptime _OT_HR = SIMD[DType.float64, 16](__HR__)
comptime _OT_AR = SIMD[DType.float64, 8](__AR__)
comptime _OT_ORD = SIMD[DType.float64, 32](__ORD__)
comptime _OT_METH = SIMD[DType.int32, 32](__METH__)
comptime _OT_C = [__C__]
comptime _OT_PTS = [__PTS__]
comptime _OT_WTS = [__WTS__]


@always_inline
def _ot_exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


@always_inline
def _ot_norm1(x: Float64) -> Float64:
    return serf[1](x / _OT_SQRT2)[0] / 2.0


@always_inline
def _ot_norm2(x: Float64) -> Float64:
    return serfc[1](x / _OT_SQRT2)[0] / 2.0


def _ot_t1(h: Float64, a: Float64, m: Float64) -> Float64:
    var j = 1.0
    var jj = 1.0
    var hs = -0.5 * h * h
    var dhs = _ot_exp(hs)
    var as2 = a * a
    var aj = a / _OT_TWOPI
    var dj = external_call["expm1", Float64](hs)
    var gj = hs * dhs
    var val = external_call["atan", Float64](a) / _OT_TWOPI
    while True:
        val += dj * aj / jj
        if m <= j:
            break
        j += 1.0
        jj += 2.0
        aj *= as2
        dj = gj - dj
        gj *= hs / j
    return val


def _ot_t2(h: Float64, a: Float64, ah: Float64, m: Float64) -> Float64:
    var i = 1.0
    var maxi = 2.0 * m + 1.0
    var hs = h * h
    var as2 = -a * a
    var y = 1.0 / hs
    var val = 0.0
    var vi = a * _ot_exp(-0.5 * ah * ah) / _OT_SQRT2PI
    var z = _ot_norm1(ah) / h
    while True:
        val += z
        if maxi <= i:
            break
        z = y * (vi - i * z)
        vi *= as2
        i += 2.0
    return val * _ot_exp(-0.5 * hs) / _OT_SQRT2PI


def _ot_t3(h: Float64, a: Float64, ah: Float64) -> Float64:
    var aa = a * a
    var hh = h * h
    var y = 1.0 / hh
    var vi = a * _ot_exp(-ah * ah / 2.0) / _OT_SQRT2PI
    var zi = _ot_norm1(ah) / h
    var res = 0.0
    comptime for i in range(31):
        comptime ci = _OT_C[i]
        res += zi * ci
        zi = y * (Float64(2 * i + 1) * zi - vi)
        vi *= aa
    return res * _ot_exp(-hh / 2.0) / _OT_SQRT2PI


def _ot_t4(h: Float64, a: Float64, m: Float64) -> Float64:
    var maxi = 2.0 * m + 1.0
    var hh = h * h
    var naa = -a * a
    var i = 1.0
    var ai = a * _ot_exp(-hh * (1.0 - naa) / 2.0) / _OT_TWOPI
    var yi = 1.0
    var res = 0.0
    while True:
        res += ai * yi
        if maxi <= i:
            break
        i += 2.0
        yi = (1.0 - hh * yi) / i
        ai *= naa
    return res


def _ot_t5(h: Float64, a: Float64) -> Float64:
    var res = 0.0
    var aa = a * a
    var nhh = -0.5 * h * h
    comptime for i in range(13):
        comptime p = _OT_PTS[i]
        comptime wt = _OT_WTS[i]
        var r = 1.0 + aa * p
        res += wt * _ot_exp(nhh * r) / r
    return res * a


def _ot_t6(h: Float64, a: Float64) -> Float64:
    var normh = _ot_norm2(h)
    var y = 1.0 - a
    var r = external_call["atan2", Float64](y, 1.0 + a)
    var res = normh * (1.0 - normh) / 2.0
    if r != 0.0:
        res -= r * _ot_exp(-y * h * h / (2.0 * r)) / _OT_TWOPI
    return res


def _ot_dispatch(h: Float64, a: Float64, ah: Float64) -> Float64:
    if h == 0.0:
        return external_call["atan", Float64](a) / _OT_TWOPI
    if a == 0.0:
        return 0.0
    if a == 1.0:
        return _ot_norm2(-h) * _ot_norm2(h) / 2.0
    var ih = 14
    for i in range(14):
        if h <= _OT_HR[i]:
            ih = i
            break
    var ia = 7
    for i in range(7):
        if a <= _OT_AR[i]:
            ia = i
            break
    var idx = Int(_OT_SEL[ia * 15 + ih])
    var m = _OT_ORD[idx]
    var meth = Int(_OT_METH[idx])
    if meth == 1:
        return _ot_t1(h, a, m)
    if meth == 2:
        return _ot_t2(h, a, ah, m)
    if meth == 3:
        return _ot_t3(h, a, ah)
    if meth == 4:
        return _ot_t4(h, a, m)
    if meth == 5:
        return _ot_t5(h, a)
    return _ot_t6(h, a)


def _owens_t(h0: Float64, a: Float64) -> Float64:
    if _isnan[1](h0)[0] or _isnan[1](a)[0]:
        return NAN
    var h = abs(h0)                    # T(-h, a) = T(h, a)
    var fa = abs(a)
    var fah = fa * h
    var res: Float64
    if fa == POS_INF:
        res = 0.5 * _ot_norm2(h)
    elif h == POS_INF:
        res = 0.0
    elif fa <= 1.0:
        res = _ot_dispatch(h, fa, fah)
    elif fah <= 0.67:
        res = 0.25 - _ot_norm1(h) * _ot_norm1(fah) - _ot_dispatch(fah, 1.0 / fa, h)
    else:
        var nh = _ot_norm2(h)
        var nah = _ot_norm2(fah)
        res = (nh + nah) / 2.0 - nh * nah - _ot_dispatch(fah, 1.0 / fa, h)
    return -res if a < 0.0 else res   # T(h, -a) = -T(h, a)


@always_inline
def vowens_t[w: Int](h: SIMD[DType.float64, w], a: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _owens_t(h[l], a[l])
    return r


# -- Gauss hypergeometric 2F1 (Cephes hyp2f1.c, as in SciPy xsf/cephes/hyp2f1.h) ---------------
comptime _HY_EPS = 1.0e-13
comptime _HY_ETHRESH = 1.0e-12
comptime _HY_MAXITER = 10000.0
comptime _HY_MACHEP = 1.11022302462515654042e-16
comptime _HY_NEG_ACC = 1.0e-13            # x < -1: accept a formula whose error estimate is this small
comptime _HY_NEG_XMAX = 250.0             # x < -1: Pfaff series only for x >= -250 (< 10^4 terms)


@always_inline
def _hy_round(x: Float64) -> Float64:
    return external_call["round", Float64](x)


@always_inline
def _hy_pow(x: Float64, y: Float64) -> Float64:
    return external_call["pow", Float64](x, y)


@always_inline
def _hy_is_pole(x: Float64) -> Bool:
    return x <= 0.0 and x == external_call["floor", Float64](x)


def _hy_gamma(x: Float64) -> Float64:
    # Cephes Gamma: inf at the poles (libm tgamma gives NaN at negative integers)
    if _hy_is_pole(x):
        return POS_INF
    return external_call["tgamma", Float64](x)


def _hy_rgamma(x: Float64) -> Float64:
    # 1 / Gamma(x), 0 at the poles, no overflow of Gamma for large |x|
    if _hy_is_pole(x):
        return 0.0
    if abs(x) < 170.0:
        return 1.0 / external_call["tgamma", Float64](x)
    var sg = Int32(0)
    var lg = external_call["lgamma_r", Float64](x, Pointer(to=sg))
    return Float64(sg) * _ot_exp(-lg)


def _hy_lgam_sgn(x: Float64) -> Tuple[Float64, Float64]:
    var sg = Int32(0)
    var lg = external_call["lgamma_r", Float64](x, Pointer(to=sg))
    return (lg, Float64(sg))


@always_inline
def _hy_psi(x: Float64) -> Float64:
    return spsi[1](x)[0]


def _hy_s2f1(a0: Float64, b0: Float64, c: Float64, x: Float64) -> Tuple[Float64, Float64]:
    # power series, with an estimate of its relative error (Cephes hys2f1)
    var a = a0
    var b = b0
    var intflag = False
    if abs(b) > abs(a):
        a = b0
        b = a0
    var ib = _hy_round(b)
    if abs(b - ib) < _HY_EPS and ib <= 0.0 and (abs(b) < abs(a) or (b == -a and a <= _HY_MAXITER)):
        var f = b
        b = a
        a = f
        intflag = abs(a) != abs(b)
    if (abs(a) > abs(c) + 1.0 or intflag) and abs(c - a) > 2.0 and abs(a) > 2.0:
        return _hy_ra(a, b, c, x)
    var i = 0.0
    var umax = 0.0
    var s = 1.0
    var u = 1.0
    var k = 0.0
    while True:
        if abs(c + k) < _HY_EPS:
            return (POS_INF, 1.0)
        var m = k + 1.0
        u = u * ((a + k) * (b + k) * x / ((c + k) * m))
        s += u
        var au = abs(u)
        if au > umax:
            umax = au
        k = m
        i += 1.0
        if i > _HY_MAXITER:
            return (s, 1.0)
        if not (s == 0.0 or abs(u / s) > _HY_MACHEP):
            break
    return (s, _HY_MACHEP * umax / abs(s) + _HY_MACHEP * i)


def _hy_ra(a: Float64, b: Float64, c: Float64, x: Float64) -> Tuple[Float64, Float64]:
    # two-term recurrence in a (AMS55 15.2.10), Cephes hyp2f1ra
    var da: Float64
    if (c < 0.0 and a <= c) or (c >= 0.0 and a >= c):
        da = _hy_round(a - c)
    else:
        da = _hy_round(a)
    var t = a - da
    var loss = 0.0
    if abs(da) > _HY_MAXITER:
        return (NAN, 1.0)
    var f2 = 0.0
    var f1: Float64
    var f0: Float64
    var r1 = _hy_s2f1(t, b, c, x)
    f1 = r1[0]
    loss += r1[1]
    if da < 0.0:
        var r0 = _hy_s2f1(t - 1.0, b, c, x)
        f0 = r0[0]
        loss += r0[1]
        t -= 1.0
        var n = 1.0
        while n < -da:
            f2 = f1
            f1 = f0
            f0 = -(2.0 * t - c - t * x + b * x) / (c - t) * f1 - t * (x - 1.0) / (c - t) * f2
            t -= 1.0
            n += 1.0
    else:
        var r0 = _hy_s2f1(t + 1.0, b, c, x)
        f0 = r0[0]
        loss += r0[1]
        t += 1.0
        var n = 1.0
        while n < da:
            f2 = f1
            f1 = f0
            f0 = -((2.0 * t - c - t * x + b * x) * f1 + (c - t) * f2) / (t * (x - 1.0))
            t += 1.0
            n += 1.0
    return (f0, loss)


def _hy_t2f1(a: Float64, b: Float64, c: Float64, x: Float64) -> Tuple[Float64, Float64]:
    # transformations for x < -1/2 and x > 0.9, then the power series (Cephes hyt2f1)
    var neg_int_a = a <= 0.0 and abs(a - _hy_round(a)) < _HY_EPS
    var neg_int_b = b <= 0.0 and abs(b - _hy_round(b)) < _HY_EPS
    var s = 1.0 - x
    if x < -0.5 and not (neg_int_a or neg_int_b):
        if b > a:
            var r = _hy_s2f1(a, c - b, c, -x / s)
            return (_hy_pow(s, -a) * r[0], r[1])
        var r = _hy_s2f1(c - a, b, c, -x / s)
        return (_hy_pow(s, -b) * r[0], r[1])
    var d = c - a - b
    var id = _hy_round(d)
    if x > 0.9 and not (neg_int_a or neg_int_b):
        if abs(d - id) > _HY_MACHEP:
            var r0 = _hy_s2f1(a, b, c, x)
            if r0[1] < _HY_ETHRESH:
                return r0
            # AMS55 15.3.6
            var rq = _hy_s2f1(a, b, 1.0 - d, s)
            var q = rq[0]
            var err = rq[1]
            var g1 = _hy_lgam_sgn(d)
            var g2 = _hy_lgam_sgn(c - a)
            var g3 = _hy_lgam_sgn(c - b)
            q *= g1[1] * g2[1] * g3[1] * _ot_exp(g1[0] - g2[0] - g3[0])
            var rr = _hy_s2f1(c - a, c - b, d + 1.0, s)
            var r = _hy_pow(s, d) * rr[0]
            var h1 = _hy_lgam_sgn(-d)
            var h2 = _hy_lgam_sgn(a)
            var h3 = _hy_lgam_sgn(b)
            r *= h1[1] * h2[1] * h3[1] * _ot_exp(h1[0] - h2[0] - h3[0])
            var y = q + r
            var mx = max(abs(q), abs(r))
            err += rr[1] + _HY_MACHEP * mx / y
            y *= _hy_gamma(c)
            return (y, err)
        # psi function expansion, AMS55 15.3.10-12 (integer c - a - b)
        var e: Float64
        var d1: Float64
        var d2: Float64
        var aid: Float64
        if id >= 0.0:
            e = d
            d1 = d
            d2 = 0.0
            aid = id
        else:
            e = -d
            d1 = 0.0
            d2 = d
            aid = -id
        var ax = external_call["log", Float64](s)
        var y = _hy_psi(1.0) + _hy_psi(1.0 + e) - _hy_psi(a + d1) - _hy_psi(b + d1) - ax
        y *= _hy_rgamma(e + 1.0)
        var p = (a + d1) * (b + d1) * s * _hy_rgamma(e + 2.0)
        var t = 1.0
        while True:
            var r = _hy_psi(1.0 + t) + _hy_psi(1.0 + t + e) - _hy_psi(a + t + d1) - _hy_psi(b + t + d1) - ax
            var q = p * r
            y += q
            p *= s * (a + t + d1) / (t + 1.0)
            p *= (b + t + d1) / (t + 1.0 + e)
            t += 1.0
            if t > _HY_MAXITER:
                return (NAN, 1.0)
            if not (y == 0.0 or abs(q / y) > _HY_EPS):
                break
        if id == 0.0:
            y *= _hy_gamma(c) / (_hy_gamma(a) * _hy_gamma(b))
            return (y, 0.0)
        var y1 = 1.0
        if aid != 1.0:
            t = 0.0
            p = 1.0
            var i = 1.0
            while i < aid:
                var r = 1.0 - e + t
                p *= s * (a + t + d2) * (b + t + d2) / r
                t += 1.0
                p /= t
                y1 += p
                i += 1.0
        p = _hy_gamma(c)
        y1 *= _hy_gamma(e) * p * (_hy_rgamma(a + d1) * _hy_rgamma(b + d1))
        y *= p * (_hy_rgamma(a + d2) * _hy_rgamma(b + d2))
        if external_call["fmod", Float64](aid, 2.0) != 0.0:    # odd aid
            y = -y
        var qq = _hy_pow(s, id)
        if id > 0.0:
            y *= qq
        else:
            y1 *= qq
        return (y + y1, 0.0)
    return _hy_s2f1(a, b, c, x)


def _hy_neg_c_equal_bc(a: Float64, b: Float64, x: Float64) -> Float64:
    # AMS55 15.4.2: b = c a non-positive integer
    if not (abs(b) < 1.0e5):
        return NAN
    var collector = 1.0
    var sum = 1.0
    var cmax = 1.0
    var k = 1.0
    while k <= -b:
        collector *= (a + k - 1.0) * x / k
        cmax = max(abs(collector), cmax)
        sum += collector
        k += 1.0
    if 1.0e-16 * (1.0 + cmax / abs(sum)) > 1.0e-7:
        return NAN
    return sum


def _hy_pser(a: Float64, b: Float64, c: Float64, x: Float64) -> Tuple[Float64, Float64]:
    # the plain power series, |x| < 1, with Cephes' estimate of its relative error (largest
    # term over the sum, plus one rounding per term). Unlike _hy_s2f1 it never switches to the
    # recurrence in a, whose error the estimate does not see: _hy_neg picks among formulas by
    # these estimates, so they must be honest.
    var umax = 0.0
    var s = 1.0
    var u = 1.0
    var k = 0.0
    while True:
        if abs(c + k) < _HY_EPS:
            return (POS_INF, POS_INF)
        u = u * ((a + k) * (b + k) * x / ((c + k) * (k + 1.0)))
        s += u
        umax = max(umax, abs(u))
        k += 1.0
        if k > _HY_MAXITER:
            return (s, POS_INF)
        if s == 0.0 or abs(u / s) <= _HY_MACHEP:
            break
    var err = _HY_MACHEP * umax / abs(s) + _HY_MACHEP * k
    if not (err == err):
        err = POS_INF
    return (s, err)


def _hy_series_dd(a: Float64, b: Float64, c: Float64, x: Float64,
                  blo: Float64, xlo: Float64) -> Float64:
    # Slow path for cancellation (#84). Work with pairs of doubles: Knuth TwoSum
    # for each shift and addition, FMA for the rounding of each product and division.
    # Even the rounding of c - b and x / (x - 1) in Pfaff matters near zeros.
    var u = 1.0
    var ulo = 0.0
    var s = 1.0
    var slo = 0.0
    var k = 0.0
    var peak = 1.0
    # Only truncate once the ratio is below q and will stay there. Past
    # the last sign change, q*(c+k)*(k+1) - x*(a+k)*(b+k) is an upward
    # quadratic. Wait until its vertex has passed, even for near-polynomials.
    var q = 0.5 * (1.0 + x)
    var start = max(0.0, max(-a, max(-b, -c)))
    start = max(start, (x * (a + b) - q * (c + 1.0)) / (1.0 - x))
    # Near x = 0.999 the series can need about 40,000 terms. The ordinary
    # 10,000-term cutoff would send it back to a cancelling transformation.
    comptime max_terms = 100000.0
    if start >= max_terms:
        return NAN
    while k < max_terms:
        var ak = _two_sum[1](a, k)
        var bk = _two_sum[1](b, k)
        var ck = _two_sum[1](c, k)
        var ab = ak[0] * bk[0]
        var abl = ak[0].fma(bk[0], -ab) + ak[0] * (bk[1] + blo) + ak[1] * bk[0]
        var num = ab * x
        var numl = ab.fma(x, -num) + abl * x + ab * xlo
        k += 1.0
        var den = ck[0] * k
        var denl = ck[0].fma(k, -den) + ck[1] * k
        var r = num / den
        var rl = ((-r).fma(den, num) + numl - r * denl) / den
        var t = u * r
        var term = _two_sum[1](t, u.fma(r, -t) + u * rl + ulo * r)
        u = term[0]
        ulo = term[1]
        var v = _two_sum[1](s, u)
        var w = _two_sum[1](v[0], v[1] + (slo + ulo))
        s = w[0]
        slo = w[1]
        peak = max(peak, abs(u))
        if k > start + 1.0 and r < q and abs(u) <= 1.0e-19 * (1.0 - x) * abs(s):
            # Even two doubles can run out of digits; defer to the other formulas.
            if peak <= 1.0e15 * abs(s) and abs(s) < POS_INF:
                return s
            return NAN
    return NAN


# Differentiate Pfaff's identity term by term. In Grad2F1Loop, z is provided
# only as log(abs(z)) and its sign. The transformed argument is at most 1/2
# and the original alternating terms can be 10^44 times the final derivative.
# The transformed sum can still cancel, so keep the residuals of each operation.
comptime _HyPair = Tuple[Float64, Float64]


@always_inline
def _hy_add(x: _HyPair, y: _HyPair) -> _HyPair:
    var t = _two_sum[1](x[0], y[0])
    return _two_sum[1](t[0], t[1] + (x[1] + y[1]))


@always_inline
def _hy_mul(x: _HyPair, y: _HyPair) -> _HyPair:
    var t = x[0] * y[0]
    return _two_sum[1](t, x[0].fma(y[0], -t) + x[0] * y[1] + x[1] * y[0])


@always_inline
def _hy_div(x: _HyPair, y: _HyPair) -> _HyPair:
    var t = x[0] / y[0]
    return _two_sum[1](t, ((-t).fma(y[0], x[0]) + x[1] - t * y[1]) / y[0])


comptime _HyGrad = Tuple[Float64, Float64, Float64, Bool]


def _hy_grad_series(a: Float64, b: Float64, c: Float64, z: Float64, direct: Bool) -> _HyGrad:
    var p = a if direct else min(a, b)
    var q = _two_sum[1](b, 0.0) if direct else _two_sum[1](c, -max(a, b))
    var den = _two_sum[1](1.0, z)
    var w = _two_sum[1](-z, 0.0) if direct else _hy_div((z, 0.0), den)
    var pref = 1.0 if direct else _hy_pow(den[0], -p)
    var logden = 0.0 if direct else _ig_log1p(z)
    var peak_p = logden
    var peak_q = 0.0
    var peak_c = 0.0
    var u: _HyPair = (1.0, 0.0)
    var up: _HyPair = (0.0, 0.0)
    var uq = up
    var uc = up
    var s = u
    var sp = up
    var sq = up
    var sc = up
    # As in _hy_series_dd, pass all sign changes and the vertex of the
    # quadratic bounding the ratio. The derivatives can outlive the value
    # series if q is a nonpositive integer, so test all four increments.
    var x = abs(w[0])
    var bound = 0.5 * (1.0 + x)
    var start = max(0.0, max(-p, max(-q[0], -c)))
    start = max(start, (x * (p + q[0]) - bound * (c + 1.0)) / (1.0 - x))
    var k = 0.0
    while k < 2048.0:
        var pk = _two_sum[1](p, k)
        var qk = _hy_add(q, (k, 0.0))
        var ck = _two_sum[1](c, k)
        k += 1.0
        var f = _hy_div(w, _hy_mul(ck, (k, 0.0)))
        var r = _hy_mul(f, _hy_mul(pk, qk))
        var uf = _hy_mul(u, f)
        up = _hy_add(_hy_mul(up, r), _hy_mul(uf, qk))
        uq = _hy_add(_hy_mul(uq, r), _hy_mul(uf, pk))
        u = _hy_mul(u, r)
        uc = _hy_add(_hy_mul(uc, r), _hy_div(u, (-ck[0], -ck[1])))
        s = _hy_add(s, u)
        sp = _hy_add(sp, up)
        sq = _hy_add(sq, uq)
        sc = _hy_add(sc, uc)
        peak_p = max(peak_p, max(abs(up[0]), abs(u[0]) * logden))
        peak_q = max(peak_q, abs(uq[0]))
        peak_c = max(peak_c, abs(uc[0]))
        if k > start + 2.0 and abs(r[0]) < bound:
            var tail = max(max(abs(u[0]), abs(up[0])), max(abs(uq[0]), abs(uc[0])))
            if tail * pref < 1.0e-20:
                # F = (1-z)^(-p) F(p, c-max(a,b); c; w). The derivative
                # in c acts on both the second and the third parameter.
                var dp = pref * _hy_add(sp, _hy_mul(s, (-logden, 0.0)))[0]
                var dm = sq[0] if direct else -pref * sq[0]
                var dc = sc[0] if direct else pref * _hy_add(sc, sq)[0]
                if not (abs(dp) < POS_INF and abs(dm) < POS_INF and abs(dc) < POS_INF):
                    break
                # A double-double carries about 31 digits. If a term is
                # 10^24 times the result (unit scale for small answers),
                # fewer than eight digits may survive the summation.
                if peak_p * pref > 1.0e24 * max(1.0, abs(dp)):
                    dp = NAN
                if peak_q * pref > 1.0e24 * max(1.0, abs(dm)):
                    dm = NAN
                if not direct:
                    peak_c = max(peak_c, peak_q)
                if peak_c * pref > 1.0e24 * max(1.0, abs(dc)):
                    dc = NAN
                if direct or a <= b:
                    return (dp, dm, dc, True)
                return (dm, dp, dc, True)
    return (NAN, NAN, NAN, False)


def _hy_grad_neg(a: Float64, b: Float64, c: Float64, logz: Float64) -> _HyGrad:
    # Defer terminating series to PyTensor: it stops differentiating at the first
    # zero factor. Also defer poles, nonfinite inputs and very large parameters.
    if not (logz <= 0.0 and abs(a) <= 64.0 and abs(b) <= 64.0 and abs(c) <= 64.0):
        return (NAN, NAN, NAN, False)
    if _hy_is_pole(a) or _hy_is_pole(b) or _hy_is_pole(c):
        return (NAN, NAN, NAN, False)
    var z = _ig_exp(logz)
    var g = _hy_grad_series(a, b, c, z, False)
    if not g[3] or z >= 1.0 or (g[0] == g[0] and g[1] == g[1] and g[2] == g[2]):
        return g
    # The original series can be better conditioned, especially when both
    # numerators are negative. Retry it with compensation, keeping each
    # successful Pfaff partial and marking only unresolved losses as NaN.
    var h = _hy_grad_series(a, b, c, z, True)
    return (g[0] if g[0] == g[0] else h[0], g[1] if g[1] == g[1] else h[1],
            g[2] if g[2] == g[2] else h[2], True)


def _hy_pfaff_dd(a: Float64, b: Float64, c: Float64, x: Float64) -> Float64:
    # Use the smaller exponent first so the transformed series has c - a - (c - b)
    # = b - a >= 0. It converges even for integer b - a, without singular Gamma ratios.
    var den = _two_sum[1](1.0, -x)
    var w = -x / den[0]
    var wl = ((-w).fma(den[0], -x) - w * den[1]) / den[0]
    var cb = _two_sum[1](c, -max(a, b))
    var p = min(a, b)
    return _hy_pow(den[0], -p) * _hy_series_dd(p, cb[0], c, w, cb[1], wl)


def _hy_1537(a: Float64, b: Float64, c: Float64, x: Float64, dist: Float64) -> Tuple[Float64, Float64]:
    # AMS55 15.3.7 for x < -1, b - a not an integer (dist: its distance to the nearest one),
    # with an estimate of the relative error: the two terms' own errors (series estimates, and
    # 16 eps for the gamma ratios, growing as 1 / dist near the poles of Gamma(b - a) and
    # Gamma(a - b)), amplified by the cancellation |tp| + |tq| over |tp + tq|.
    var rp = _hy_pser(a, 1.0 - c + a, 1.0 - b + a, 1.0 / x)
    var rq = _hy_pser(b, 1.0 - c + b, 1.0 - a + b, 1.0 / x)
    var gc = _hy_gamma(c)
    var tp = gc * _hy_gamma(b - a) * (_hy_rgamma(b) * _hy_rgamma(c - a)) * rp[0] * _hy_pow(-x, -a)
    var tq = gc * _hy_gamma(a - b) * (_hy_rgamma(a) * _hy_rgamma(c - b)) * rq[0] * _hy_pow(-x, -b)
    var y = tp + tq
    var g = 16.0 * _HY_MACHEP * (1.0 + 1.0 / dist)
    var err = (abs(tp) * (rp[1] + g) + abs(tq) * (rq[1] + g)) / abs(y)
    if not (err == err):                  # NaN (y = 0, or inf terms): no usable estimate
        err = POS_INF
    return (y, err)


def _hy_neg(a: Float64, b: Float64, c: Float64, x: Float64) -> Float64:
    # x < -1, a and b not non-positive integers, c not a non-positive integer (#84). Three
    # formulas for the same value, each with an error estimate, tried cheapest first until one
    # is good to _HY_NEG_ACC; else the one with the smallest estimate:
    #   15.3.7, the 1/x transformation (x < -2 only at first: two series in 1/x, |1/x| < 1/2);
    #   Pfaff, (1 - x)^-a 2F1(a, c - b; c; w), w = x / (x - 1) in (1/2, 1), keeping the smaller
    #   of |a|, |b| first, then the other. Its series in w needs about 37 (1 - x) terms, so it
    #   is tried only for x >= -_HY_NEG_XMAX.
    # Each of them can lose many digits to cancellation (Cephes used 15.3.7 for x < -2 and Pfaff
    # otherwise, up to 1.5e-8 relative error); rarely all three do at once, mostly near zeros
    # of 2F1 where the value itself is ill-conditioned.
    var s = 1.0 - x
    var w = -x / s
    var t1 = abs(b - a)
    var dist = abs(t1 - _hy_round(t1))
    var has_t = dist > _HY_EPS
    var best = NAN
    var best_err = POS_INF
    var t_done = False
    if has_t and x < -2.0:
        var rt = _hy_1537(a, b, c, x, dist)
        t_done = True
        if rt[1] <= _HY_NEG_ACC:
            return rt[0]
        best = rt[0]
        best_err = rt[1]
    if x >= -_HY_NEG_XMAX:
        var a1 = a
        var b1 = b
        if abs(b) < abs(a):
            a1 = b
            b1 = a
        var r1 = _hy_pser(a1, c - b1, c, w)
        var v1 = _hy_pow(s, -a1) * r1[0]
        if r1[1] <= _HY_NEG_ACC:
            return v1
        if r1[1] < best_err:
            best = v1
            best_err = r1[1]
        var r2 = _hy_pser(b1, c - a1, c, w)
        if r2[1] < best_err:
            best = _hy_pow(s, -b1) * r2[0]
            best_err = r2[1]
    if has_t and not t_done:
        var rt = _hy_1537(a, b, c, x, dist)
        if rt[1] < best_err:
            best = rt[0]
            best_err = rt[1]
    if not (best_err < POS_INF):
        # nothing usable (integer b - a and x < -_HY_NEG_XMAX, or every series failed):
        # Cephes' route, Pfaff and then 15.3.6 or its digamma form 15.3.10-12 at 1 - w
        if abs(a) < abs(b):
            return _hy_pow(s, -a) * _hyp2f1(a, c - b, c, w)
        return _hy_pow(s, -b) * _hyp2f1(b, c - a, c, w)
    return best


def _hy_cneg(a: Float64, b: Float64, c: Float64, x: Float64) -> Tuple[Float64, Float64]:
    # c < 0 (not an integer), |x| < 1 (#84): the plain series, and for x < 0 also both Pfaff
    # forms (1 - x)^-a 2F1(a, c - b; c; x / (x - 1)) and the one with a and b swapped, whose
    # argument is in (0, 1/2); the value with the smallest error estimate. Cephes instead
    # applies Euler's transformation for c - a - b <= -1 and the recurrence in a for large |a|,
    # which lose up to 2.6e-5 here; _hyp2f1 uses this when its estimate is below _HY_ETHRESH.
    var r = _hy_pser(a, b, c, x)
    if r[1] <= _HY_NEG_ACC or x > 0.0:
        return r
    var s = 1.0 - x
    var w = -x / s
    var r1 = _hy_pser(a, c - b, c, w)
    if r1[1] < r[1]:
        r = (_hy_pow(s, -a) * r1[0], r1[1])
    var r2 = _hy_pser(b, c - a, c, w)
    if r2[1] < r[1]:
        r = (_hy_pow(s, -b) * r2[0], r2[1])
    return r


def _hyp2f1(a: Float64, b: Float64, c: Float64, x: Float64) -> Float64:
    var ax = abs(x)
    var s = 1.0 - x
    var ia = _hy_round(a)
    var ib = _hy_round(b)
    if x == 0.0:
        return 1.0
    var d = c - a - b
    var id = _hy_round(d)
    if (a == 0.0 or b == 0.0) and c != 0.0:
        return 1.0
    if a == -1.0 and c != 0.0:
        var res = 1.0 - (b / c) * x      # hyp2f1(-1, b; c; x) = 1 - (b / c) x
        if abs(res) < 1.0e-15:
            return 0.0
        return res
    var neg_int_a = a <= 0.0 and abs(a - ia) < _HY_EPS
    var neg_int_b = b <= 0.0 and abs(b - ib) < _HY_EPS
    var neg_ab = neg_int_a or neg_int_b
    # Preserve the original parameters before Euler can round c - a or c - b.
    # The compensated route covers the wide test range and its transformed
    # parameters. Larger arguments can overflow even when the final value fits.
    if not neg_ab and not _hy_is_pole(c) and max(abs(a), max(abs(b), abs(c))) <= 24.0:
        if x >= -_HY_NEG_XMAX and x < 0.0 and (x < -1.0 or c < 0.0 or max(abs(a), abs(b)) > 2.0):
            # For large negative x, the series in 1/x is much shorter. Accept
            # its result only away from integer differences and cancellation.
            if x < -2.0:
                var dist = abs((b - a) - _hy_round(b - a))
                var ca = c - a
                var cb = c - b
                if (dist > 0.1 and (ca > 0.0 or abs(ca - _hy_round(ca)) > 0.1)
                        and (cb > 0.0 or abs(cb - _hy_round(cb)) > 0.1)):
                    var rt = _hy_1537(a, b, c, x, dist)
                    if rt[1] <= 3.0e-14:
                        return rt[0]
            var y = _hy_pfaff_dd(a, b, c, x)
            if abs(y) < POS_INF:
                return y
        if x > 0.0 and x < 1.0 and (a * b < 0.0 or c < 0.0):
            var y = _hy_series_dd(a, b, c, x, 0.0, 0.0)
            if abs(y) < POS_INF:
                return y
    if c < 0.0 and ax < 1.0 and not neg_ab:
        var rs = _hy_cneg(a, b, c, x)
        if rs[1] <= _HY_ETHRESH:
            return rs[0]
    if d <= -1.0 and not (abs(d - id) > _HY_EPS and s < 0.0) and not neg_ab:
        return _hy_pow(s, d) * _hyp2f1(c - a, c - b, c, x)
    if d <= 0.0 and x == 1.0 and not neg_ab:
        return POS_INF
    if ax < 1.0 or x == -1.0:
        if abs(b - c) < _HY_EPS:          # 2F1(a, b; b; x) = (1 - x)^-a
            if neg_int_b:
                return _hy_neg_c_equal_bc(a, b, x)
            return _hy_pow(s, -a)
        if abs(a - c) < _HY_EPS:
            return _hy_pow(s, -b)
    if c <= 0.0:
        var ic = _hy_round(c)
        if abs(c - ic) < _HY_EPS:         # c a non-positive integer: does the series end first?
            if (neg_int_a and ia > ic) or (neg_int_b and ib > ic):
                return _hy_t2f1(a, b, c, x)[0]
            return POS_INF
    if neg_ab:                            # polynomial
        return _hy_t2f1(a, b, c, x)[0]
    if x < -1.0:
        return _hy_neg(a, b, c, x)
    if ax > 1.0:                          # series diverges
        return POS_INF
    var p = c - a
    var pr = _hy_round(p)
    var neg_int_cacb = pr <= 0.0 and abs(p - pr) < _HY_EPS
    var r = c - b
    var rr = _hy_round(r)
    if rr <= 0.0 and abs(r - rr) < _HY_EPS:
        neg_int_cacb = True
    if abs(ax - 1.0) < _HY_EPS:           # |x| = 1
        if x > 0.0:
            if neg_int_cacb:
                if d >= 0.0:
                    return _hy_pow(s, d) * _hy_s2f1(c - a, c - b, c, x)[0]
                return POS_INF
            if d <= 0.0:
                return POS_INF
            return _hy_gamma(c) * _hy_gamma(d) * (_hy_rgamma(p) * _hy_rgamma(r))
        if d <= -1.0:
            return POS_INF
    if d < 0.0:
        # try the power series, else make d > 0 by the recurrence on c (AMS55 15.2.27)
        var ry = _hy_t2f1(a, b, c, x)
        var y = ry[0]
        if ry[1] < _HY_ETHRESH:
            return y
        var aid = 2.0 - id
        var e = c + aid
        if e == c:
            return y
        var dd2 = _hyp2f1(a, b, e, x)
        var dd1 = _hyp2f1(a, b, e + 1.0, x)
        var q = a + b + 1.0
        var i = 0.0
        while i < aid:
            var rm = e - 1.0
            y = (e * (rm - (2.0 * e - q) * x) * dd2 + (e - a) * (e - b) * x * dd1) / (e * rm * s)
            e = rm
            dd1 = dd2
            dd2 = y
            i += 1.0
        return y
    if neg_int_cacb:                      # AMS55 15.3.3
        return _hy_pow(s, d) * _hy_s2f1(c - a, c - b, c, x)[0]
    return _hy_t2f1(a, b, c, x)[0]


@always_inline
def vhyp2f1[w: Int](a: SIMD[DType.float64, w], b: SIMD[DType.float64, w],
                    c: SIMD[DType.float64, w], z: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _hyp2f1(a[l], b[l], c[l], z[l])
    return r
'''


def _join(vals, n=None, pad=0):
    vals = list(vals) + [pad] * ((n or len(vals)) - len(vals))
    return ", ".join(repr(v) for v in vals)


def source() -> str:
    """Mojo source of the Owen's T and 2F1 kernels."""
    return (SRC.replace("__SEL__", _join(_SEL, 128))
            .replace("__HR__", _join([float(v) for v in _HRANGE], 16, float("inf")).replace("inf", "POS_INF"))
            .replace("__AR__", _join([float(v) for v in _ARANGE], 8, float("inf")).replace("inf", "POS_INF"))
            .replace("__ORD__", _join([float(v) for v in _ORD], 32, 0.0))
            .replace("__METH__", _join(_METH, 32))
            .replace("__C__", _join(_C)).replace("__PTS__", _join(_PTS)).replace("__WTS__", _join(_WTS)))
