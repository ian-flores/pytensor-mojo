"""Regularized incomplete gamma and beta functions for generated Mojo code (issue #20).

Per-lane scalar kernels (like ``vpolygamma``), spliced into the prelude by
``mojo_math.prelude()``:

* ``vgammainc[w](a, x)`` = P(a, x), ``vgammaincc[w](a, x)`` = Q(a, x) = 1 - P(a, x). The branch
  layout for a < 1e7 follows SciPy's Cephes ``igam`` / ``igamc``:
  the power series of P for x <= max(a, 1), the continued fraction of Q above (modified Lentz
  in Cephes' p/q form, rescaled before overflow), and for x <= 1.1 the series of Q
  (``igamc_series``: ``-expm1(a log x - lgamma(1 + a))`` minus a short alternating sum) where Q
  is small and 1 - P would cancel. lgamma(1 + a) uses its Taylor series in zeta values for
  |a| <= 1/2 (and around a = 1), so it keeps relative accuracy near its zeros.
* ``vbetainc[w](a, b, x)`` = I_x(a, b). For min(a,b) < 1e7 use the Cephes power series,
  the DiDonato-Morris BFRAC continued fraction when both shapes exceed one, or one of
  Cephes' two continued fractions (``incbcf``, ``incbd``) for smaller shapes.
* With all shapes >= 1e7, transform the gamma or beta density to saddle-point
  coordinates and integrate its uniform expansion through the sixth power.

The prefactors x^a e^-x / Gamma(a) and x^a (1 - x)^b / B(a, b) are where the naive form
``exp(a log x - x - lgamma(a))`` loses accuracy (the exponent cancels to a small number for
large a). They are computed instead with Stirling's remainder g*(a) = log Gamma(a) -
((a - 1/2) log a - a + log(2 pi) / 2) (16 terms of its asymptotic series, used for a >= 7) and
log1pmx(t) = log(1 + t) - t (series in u = t / (2 + t) for -1/2 < t <= 1), so for a >= 7

    x^a e^-x / Gamma(a)  = sqrt(a / 2 pi) exp(a log1pmx((x - a) / a) - g*(a)),

and for a, b >= 7, with s = (x (a + b) - a) / a and r = -(a / b) s (the linear terms cancel
exactly),

    x^a y^b / B(a, b)   = sqrt(a b / (2 pi (a + b))) exp(a log1pmx(s) + b log1pmx(r)
                                                     + g*(a + b) - g*(a) - g*(b)).

Smaller parameters use pow and libm tgamma (each within an ulp), or, when one beta parameter is
small and the other large, lgamma(a + b) - lgamma(b) through g* so it does not cancel. Of x and
1 - x the kernel always uses whichever is exact (the input, or 1 - x when x >= 1/2).

Iteration caps: 100000 terms for the gamma series and continued fraction, 20000 for the
beta continued fractions. A sum or fraction that has not converged by then returns NaN.
Edge values follow SciPy: P(0, x > 0) = 1, Q(0, x > 0) = 0, I_x(0, b) = 1 for x > 0,
I_x(a, 0) = 0 for x < 1, NaN outside the domain.
"""
from __future__ import annotations

from fractions import Fraction


def _bernoulli(nmax):
    """B_0..B_nmax as Fractions (Akiyama-Tanigawa)."""
    a = [Fraction(0)] * (nmax + 1)
    out = []
    for m in range(nmax + 1):
        a[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        out.append(a[0])
    out[1] = -out[1] if out[1] > 0 else out[1]
    return out


def _stirling_coefs(k):
    b = _bernoulli(2 * k)
    return [float(b[2 * j] / (2 * j * (2 * j - 1))) for j in range(1, k + 1)]


def _zeta_values(nmax):
    """zeta(n) for n = 2..nmax as doubles (Euler-Maclaurin in exact rationals, then rounded)."""
    from decimal import Decimal, localcontext
    b = _bernoulli(40)
    out = []
    with localcontext() as ctx:
        ctx.prec = 40
        for n in range(2, nmax + 1):
            N = 20
            s = sum(Decimal(k) ** -n for k in range(1, N))
            s += Decimal(N) ** (1 - n) / (n - 1) + Decimal(N) ** -n / 2
            # Euler-Maclaurin: sum_j B_2j / (2j)! * n (n+1) ... (n+2j-2) N^(-n-2j+1)
            rising = Decimal(n)
            fact = Decimal(2)
            for j in range(1, 15):
                s += Decimal(b[2 * j].numerator) / Decimal(b[2 * j].denominator) / fact * rising \
                    * Decimal(N) ** (-n - 2 * j + 1)
                rising *= (n + 2 * j - 1) * (n + 2 * j)
                fact *= (2 * j + 1) * (2 * j + 2)
            out.append(float(s))
    return out


_STIRLING = _stirling_coefs(16)
_ZETA = _zeta_values(42)

SRC = r'''
# ---- Issue #20: regularized incomplete gamma / beta (pytensor_mojo/mojo_incomplete.py) ----
comptime _IG_EPS = 1.1102230246251565e-16          # 2^-53, Cephes MACHEP
comptime _IG_BIG = 4.503599627370496e15
comptime _IG_BIGINV = 2.22044604925031308085e-16
comptime _IG_SQRT_INV_2PI = 0.3989422804014327     # 1 / sqrt(2 pi)
comptime _IG_EULER = 0.5772156649015329
comptime _IG_MAXITER = 100000                     # gamma series / continued fraction
comptime _IG_STIRLING = [__STIRLING__]
comptime _IG_ZETA = [__ZETA__]                     # zeta(2), zeta(3), ..., zeta(42)


@always_inline
def _ig_log(x: Float64) -> Float64:
    return external_call["log", Float64](x)


@always_inline
def _ig_log1p(x: Float64) -> Float64:
    return external_call["log1p", Float64](x)


@always_inline
def _ig_exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


@always_inline
def _ig_pow(x: Float64, y: Float64) -> Float64:
    return external_call["pow", Float64](x, y)


@always_inline
def _ig_tgamma(x: Float64) -> Float64:
    return external_call["tgamma", Float64](x)


@always_inline
def _ig_lgamma(x: Float64) -> Float64:
    var sg = Int32(0)
    return external_call["lgamma_r", Float64](x, Pointer(to=sg))


@always_inline
def _ig_isnan(x: Float64) -> Bool:
    return _isnan[1](x)[0]


def _ig_log1pmx(t: Float64) -> Float64:
    # log(1 + t) - t. For -1/2 < t <= 1: log(1 + t) = 2 atanh(u), u = t / (2 + t) in [-1/3, 1/3],
    # and 2 u - t = -t^2 / (2 + t), so the result is -t^2 / (2 + t) + 2 (u^3/3 + u^5/5 + ...).
    if t > -0.5 and t <= 1.0:
        var u = t / (2.0 + t)
        var u2 = u * u
        var p = u * u2
        var s = 0.0
        var k = 3.0
        for _ in range(40):
            var term = p / k
            s += term
            if abs(term) <= 1.0e-17 * abs(s):
                break
            p *= u2
            k += 2.0
        return 2.0 * s - t * t / (2.0 + t)
    return _ig_log1p(t) - t


def _ig_alog1pmx(a: Float64, ratio: Float64, t: Float64) -> Float64:
    # a (log(ratio) - t) with ratio = 1 + t: log1pmx(t) near t = 0, but log of the ratio
    # (formed from the exact operands) once 1 + t has lost relative accuracy (t <= -1/2)
    if t > -0.5:
        return a * _ig_log1pmx(t)
    return a * _ig_log(ratio) - a * t


def _ig_lgamstar(a: Float64) -> Float64:
    # Stirling remainder log Gamma(a) - ((a - 1/2) log a - a + log(2 pi) / 2), a >= 7
    # (16 terms: the last is below 1e-18 at a = 7)
    var r = 1.0 / a
    var r2 = r * r
    var p = r
    var s = 0.0
    comptime for k in range(16):
        comptime c = _IG_STIRLING[k]
        s += c * p
        p *= r2
    return s


def _ig_lgam1p_taylor(x: Float64) -> Float64:
    # lgamma(1 + x) = -euler x + sum_(n >= 2) (-1)^n zeta(n) x^n / n, |x| <= 1/4
    if x == 0.0:
        return 0.0
    var res = -_IG_EULER * x
    var xfac = -x
    comptime for n in range(2, 42):
        comptime z = _IG_ZETA[n - 2]
        xfac *= -x
        res += z * xfac / Float64(n)
    return res


def _ig_lgam1p(x: Float64) -> Float64:
    # lgamma(1 + x), accurate near its zeros x = 0 and x = 1. The Taylor series is used only
    # for |x| <= 1/4 (41 terms leave < 1e-26); elsewhere lgamma(1 + x) is far from its zeros
    # and the rounding of 1 + x costs < 1 ulp
    if abs(x) <= 0.25:
        return _ig_lgam1p_taylor(x)
    if abs(x - 1.0) <= 0.25:
        return _ig_log(x) + _ig_lgam1p_taylor(x - 1.0)
    return slgamma[1](x + 1.0)[0]


def _ig_fac(a: Float64, x: Float64, plus1: Bool) -> Float64:
    # x^a e^-x / Gamma(a)  (plus1: / Gamma(a + 1)), a > 0, 0 < x < inf
    var f: Float64
    if a >= 7.0:
        var t = (x - a) / a
        var front = _IG_SQRT_INV_2PI * external_call["sqrt", Float64](a)
        if t < -0.6:
            # tail x < 0.4 a: (x / a)^a by pow costs ~ a eps, exp of a log(x / a) would cost
            # a |log(x / a)| eps
            var pa = _ig_pow(x / a, a)
            if pa >= 2.3e-308:
                f = front * pa * _ig_exp((a - x) - _ig_lgamstar(a))
                return f / a if plus1 else f
        f = front * _ig_exp(_ig_alog1pmx(a, x / a, t) - _ig_lgamstar(a))
        return f / a if plus1 else f
    if x < 700.0:
        # pow, exp and tgamma are each within an ulp; a < 7 and x < 700 cannot overflow
        return _ig_pow(x, a) * _ig_exp(-x) / _ig_tgamma(a + 1.0 if plus1 else a)
    return _ig_exp(a * _ig_log(x) - x - (_ig_lgam1p(a) if plus1 else _ig_lgamma(a)))


def _ig_pseries(a: Float64, x: Float64) -> Float64:
    # P(a, x) = x^a e^-x / Gamma(a + 1) * sum_(n >= 0) x^n / ((a + 1) ... (a + n))
    var r = a
    var c = 1.0
    var ans = 1.0
    var ok = False
    for _ in range(_IG_MAXITER):
        r += 1.0
        c *= x / r
        ans += c
        # the remaining terms shrink by x / (r + 1) or faster: stop when their geometric bound
        # c x / (r + 1 - x) is below eps (for a near x the terms decay slowly)
        if c <= _IG_EPS * ans and c * x <= _IG_EPS * ans * (r + 1.0 - x):
            ok = True
            break
    if not ok:
        return NAN      # not converged (a above ~1e8 with x near a)
    return ans * _ig_fac(a, x, True)


def _ig_qcf(a: Float64, x: Float64) -> Float64:
    # Q(a, x) by the continued fraction (Cephes igamc_continued_fraction)
    var y = 1.0 - a
    var z = x + y + 1.0
    var c = 0.0
    var pkm2 = 1.0
    var qkm2 = x
    var pkm1 = x + 1.0
    var qkm1 = z * x
    var ans = pkm1 / qkm1
    var ok = False
    for _ in range(_IG_MAXITER):
        c += 1.0
        y += 1.0
        z += 2.0
        var yc = y * c
        var pk = pkm1 * z - pkm2 * yc
        var qk = qkm1 * z - qkm2 * yc
        var t = 1.0
        if qk != 0.0:
            var r = pk / qk
            t = abs((ans - r) / r)
            ans = r
        pkm2 = pkm1
        pkm1 = pk
        qkm2 = qkm1
        qkm1 = qk
        if abs(pk) > _IG_BIG:
            pkm2 *= _IG_BIGINV
            pkm1 *= _IG_BIGINV
            qkm2 *= _IG_BIGINV
            qkm1 *= _IG_BIGINV
        if t <= _IG_EPS:
            ok = True
            break
    if not ok:
        return NAN      # not converged (a above ~1e8 with x near a)
    return ans * _ig_fac(a, x, False)


def _ig_qseries(a: Float64, x: Float64) -> Float64:
    # Q(a, x) for x <= 1.1 where it is small (Cephes igamc_series):
    # Q = -expm1(a log x - lgamma(1 + a)) - x^a / Gamma(a) sum_(n >= 1) (-x)^n / (n! (a + n))
    var fac = 1.0
    var s = 0.0
    var n = 1.0
    for _ in range(2000):
        fac *= -x / n
        var term = fac / (a + n)
        s += term
        if abs(term) <= _IG_EPS * abs(s):
            break
        n += 1.0
    var logx = _ig_log(x)
    var t = -external_call["expm1", Float64](a * logx - _ig_lgam1p(a))
    return t - _ig_pow(x, a) / _ig_tgamma(a) * s


def _ig_uniform(v: Float64, left: Bool, d: Float64, e: Float64, upper: Bool) -> Float64:
    # Uniform expansion at the mean for both gamma and beta. In coordinates
    # t = (x-a)/sqrt(a) or ((a+b)x-a)/sqrt(ab/(a+b)), write the density as
    # C exp(-v(t))/D(t), where D=1+d*t+e*t^2 and v'=t/D. The signed root
    # u=sign(t)*sqrt(2v) makes the density C exp(-u^2/2) H(u), H=u/t.
    # Matching powers in H-u*H' = H^3+d*u*H^2+e*u^2*H yields h_0=1 and
    # h_1..h_6 below. With shapes >= 1e7, |d*u| <= 0.013 and |e*u^2|
    # <= 8e-5 throughout the representable tails (|u| < 40).
    if v >= 800.0:
        return 1.0 if upper == left else 0.0
    var u = external_call["sqrt", Float64](2.0 * v)
    if left:
        u = -u
    var d2 = d * d
    var h1 = -d / 3.0
    var h2 = (d2 - 3.0 * e) / 12.0
    var h3 = d * (-2.0 * d2 + 9.0 * e) / 135.0
    var h4 = h2 * h2 / 6.0
    var h5 = d * (d2 * (2.0 * d2 - 15.0 * e) + 27.0 * e * e) / 5670.0
    var h6 = (d2 * (d2 * (-139.0 * d2 + 1251.0 * e) - 3321.0 * e * e) + 2025.0 * e * e * e) / 777600.0
    # Integrate the polynomial against the Gaussian by parts. The full
    # integral (even moments only) normalizes both tails. Evaluate the
    # small tail directly, including in the subnormal range.
    var m2 = u
    var m3 = u * u + 2.0
    var m4 = u * (u * u + 3.0)
    var m5 = u * u * u * u + 4.0 * m3
    var m6 = u * u * u * u * u + 5.0 * m4
    var corr = h1 + h2 * m2 + h3 * m3 + h4 * m4 + h5 * m5 + h6 * m6
    corr *= _IG_SQRT_INV_2PI * _ig_exp(-v) / (1.0 + h2 + 3.0 * h4 + 15.0 * h6)
    var tail = 0.5 * external_call["erfc", Float64](abs(u) * 0.7071067811865475244)
    tail += -corr if left else corr
    return 1.0 - tail if upper == left else tail


def _ig_large(a: Float64, x: Float64, upper: Bool) -> Float64:
    var y = (x - a) / a
    if abs(y) > 0.02:
        return 1.0 if upper == (y < 0.0) else 0.0
    return _ig_uniform(-a * _ig_log1pmx(y), y < 0.0, 1.0 / external_call["sqrt", Float64](a), 0.0, upper)


def _ib_large(a: Float64, b: Float64, x: Float64) -> Float64:
    # Keep the low part of a+b and fuse multiplication with subtraction:
    # near the mean even one ulp lost in (a+b)*x can move the CDF by 1.
    var scale = 0.5 if a + b == POS_INF else 1.0
    var ab = _two_sum[1](scale * a, scale * b)
    var delta = (ab[0].fma(x, -scale * a) + ab[1] * x) / scale
    var y = delta / a
    var z = -delta / b
    if max(abs(y), abs(z)) > 0.02:
        return 1.0 if delta > 0.0 else 0.0
    var m = external_call["sqrt", Float64](min(a, b) / (1.0 + min(a, b) / max(a, b)))
    var v = -a * _ig_log1pmx(y) - b * _ig_log1pmx(z)
    return _ig_uniform(v, delta < 0.0, m / a - m / b, -(m / a) * (m / b), False)


def _igam(a: Float64, x: Float64) -> Float64:
    if _ig_isnan(a) or _ig_isnan(x) or a < 0.0 or x < 0.0:
        return NAN
    if a == 0.0:
        return 1.0 if x > 0.0 else NAN
    if x == 0.0:
        return 0.0
    if a == POS_INF:
        return NAN if x == POS_INF else 0.0
    if x == POS_INF:
        return 1.0
    if a >= 1.0e7:
        return _ig_large(a, x, False)
    if x > 1.0 and x > a:
        return 1.0 - _ig_qcf(a, x)
    return _ig_pseries(a, x)


def _igamc(a: Float64, x: Float64) -> Float64:
    if _ig_isnan(a) or _ig_isnan(x) or a < 0.0 or x < 0.0:
        return NAN
    if a == 0.0:
        return 0.0 if x > 0.0 else NAN
    if x == 0.0:
        return 1.0
    if a == POS_INF:
        return NAN if x == POS_INF else 1.0
    if x == POS_INF:
        return 0.0
    if a >= 1.0e7:
        return _ig_large(a, x, True)
    if x > 1.1:
        if x < a:
            return 1.0 - _ig_pseries(a, x)
        return _ig_qcf(a, x)
    if x <= 0.5:
        if -0.4 / _ig_log(x) < a:
            return 1.0 - _ig_pseries(a, x)
        return _ig_qseries(a, x)
    if x * 1.1 < a:
        return 1.0 - _ig_pseries(a, x)
    return _ig_qseries(a, x)


@always_inline
def vgammainc[w: Int](a: SIMD[DType.float64, w], x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _igam(a[l], x[l])
    return r


@always_inline
def vgammaincc[w: Int](a: SIMD[DType.float64, w], x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _igamc(a[l], x[l])
    return r


# -- incomplete beta -------------------------------------------------------------------------
@always_inline
def _ib_logs(x: Float64, xc: Float64) -> Tuple[Float64, Float64]:
    # (log x, log(1 - x)) from whichever of x, xc = 1 - x is exact (the one <= 1/2 is)
    if x <= 0.5:
        return (_ig_log(x), _ig_log1p(-x))
    return (_ig_log1p(-xc), _ig_log(xc))


def _ib_prefactor(a: Float64, b: Float64, x: Float64, xc: Float64) -> Float64:
    # x^a (1 - x)^b / B(a, b), a, b > 0, 0 < x < 1, xc = 1 - x
    if a >= 7.0 and b >= 7.0:
        var ab = a + b
        var num = (x * ab - a) if x <= 0.5 else (b - xc * ab)   # (a + b) (x - a / (a + b))
        # s = num / a = x / x0 - 1 and r = -num / b = (1 - x) / (1 - x0) - 1; when one is
        # below -1/2, the ratio is formed from x (or 1 - x), which is then the exact one
        var g = _ig_lgamstar(ab) - _ig_lgamstar(a) - _ig_lgamstar(b)
        var front = _IG_SQRT_INV_2PI * external_call["sqrt", Float64](a) * external_call["sqrt", Float64](b / ab)
        # tail, x < 0.4 x0 (or 1 - x < 0.4 (1 - x0)): (x / x0)^a by pow of the exact x costs ~ a eps,
        # where exp of its logarithm would cost a |log(x / x0)| eps; the other factor stays in
        # log1pmx form, (1 + r)^b = exp(b log1pmx(r) - num) since b r = -num
        if num / a < -0.6:
            var pa = _ig_pow(x * (ab / a), a)
            if pa >= 2.3e-308:
                return front * pa * _ig_exp(g + _ig_alog1pmx(b, xc * (ab / b), -num / b) - num)
        if -num / b < -0.6:
            var pb = _ig_pow(xc * (ab / b), b)
            if pb >= 2.3e-308:
                return front * pb * _ig_exp(g + _ig_alog1pmx(a, x * (ab / a), num / a) + num)
        var e = (_ig_alog1pmx(a, x * (ab / a), num / a)
                 + _ig_alog1pmx(b, xc * (ab / b), -num / b))
        return front * _ig_exp(e + g)
    var lg = _ib_logs(x, xc)
    var lx = lg[0]
    var ly = lg[1]
    if a < 7.0 and b < 7.0:
        # pow and libm tgamma (arguments below 14, where it is within an ulp)
        var xa = _ig_pow(x, a) if x <= 0.5 else _ig_exp(a * lx)
        var yb = _ig_exp(b * ly) if x <= 0.5 else _ig_pow(xc, b)
        if xa > 1.0e-290 and yb > 1.0e-290:
            return xa * yb * (_ig_tgamma(a + b) / _ig_tgamma(a) / _ig_tgamma(b))
    else:
        # one small parameter s < 7, one large l >= 7:
        # Gamma(s + l) / Gamma(l) = l^s exp((s + l - 1/2) log1p(s / l) - s + g*(s + l) - g*(l)).
        # The power of the exact one of x, 1 - x comes from pow (no exp(a log x) error in the
        # tails), the small parameter's power is taken of (base * l).
        var xa: Float64
        var yb: Float64
        var rest: Float64
        if b >= a:
            xa = _ig_pow(x * b, a) if x <= 0.5 else _ig_exp(a * (lx + _ig_log(b)))
            yb = _ig_exp(b * ly) if x <= 0.5 else _ig_pow(xc, b)
            rest = (a + b - 0.5) * _ig_log1p(a / b) - a + _ig_lgamstar(a + b) - _ig_lgamstar(b)
            if xa > 2.3e-308 and yb > 2.3e-308:
                return xa * yb * _ig_exp(rest) / _ig_tgamma(a)
        else:
            xa = _ig_pow(x, a) if x <= 0.5 else _ig_exp(a * lx)
            yb = _ig_exp(b * (ly + _ig_log(a))) if x <= 0.5 else _ig_pow(xc * a, b)
            rest = (a + b - 0.5) * _ig_log1p(b / a) - b + _ig_lgamstar(a + b) - _ig_lgamstar(a)
            if xa > 2.3e-308 and yb > 2.3e-308:
                return xa * yb * _ig_exp(rest) / _ig_tgamma(b)
        var L: Float64
        if b >= a:
            L = (a * (lx + _ig_log(b)) + b * ly + (a + b - 0.5) * _ig_log1p(a / b) - a
                 + _ig_lgamstar(a + b) - _ig_lgamstar(b) - _ig_lgamma(a))
        else:
            L = (b * (ly + _ig_log(a)) + a * lx + (a + b - 0.5) * _ig_log1p(b / a) - b
                 + _ig_lgamstar(a + b) - _ig_lgamstar(a) - _ig_lgamma(b))
        return _ig_exp(L)
    return _ig_exp(a * lx + b * ly + _ig_lgamma(a + b) - _ig_lgamma(a) - _ig_lgamma(b))


def _ib_pseries(a: Float64, b: Float64, x: Float64, xc: Float64) -> Float64:
    # Cephes pseries: I_x(a, b) = x^a / B(a, b) (1/a + sum), for b x <= 1 and x <= 0.95
    var ai = 1.0 / a
    var u = (1.0 - b) * x
    var v = u / (a + 1.0)
    var t1 = v
    var t = u
    var n = 2.0
    var s = 0.0
    var z = _IG_EPS * ai
    for _ in range(100000):
        if abs(v) <= z:
            break
        u = (n - b) * x / n
        t *= u
        v = t / (a + n)
        s += v
        n += 1.0
    s += t1
    s += ai
    var ly = _ib_logs(x, xc)[1]
    # x^a / B(a, b) = prefactor / (1 - x)^b, and (1 - x)^b is in [e^-3, 1] here
    return s * _ib_prefactor(a, b, x, xc) * _ig_exp(-b * ly)


def _ib_cf1(a: Float64, b: Float64, x: Float64) -> Float64:
    # Cephes incbcf: continued fraction #1
    var k1 = a
    var k2 = a + b
    var k3 = a
    var k4 = a + 1.0
    var k5 = 1.0
    var k6 = b - 1.0
    var k7 = k4
    var k8 = a + 2.0
    var pkm2 = 0.0
    var qkm2 = 1.0
    var pkm1 = 1.0
    var qkm1 = 1.0
    var ans = 1.0
    var r = 1.0
    var thresh = 3.0 * _IG_EPS
    var ok = False
    for _ in range(20000):
        var xk = -(x * k1 * k2) / (k3 * k4)
        var pk = pkm1 + pkm2 * xk
        var qk = qkm1 + qkm2 * xk
        pkm2 = pkm1
        pkm1 = pk
        qkm2 = qkm1
        qkm1 = qk
        xk = (x * k5 * k6) / (k7 * k8)
        pk = pkm1 + pkm2 * xk
        qk = qkm1 + qkm2 * xk
        pkm2 = pkm1
        pkm1 = pk
        qkm2 = qkm1
        qkm1 = qk
        if qk != 0.0:
            r = pk / qk
        var t = 1.0
        if r != 0.0:
            t = abs((ans - r) / r)
            ans = r
        if t < thresh:
            ok = True
            break
        k1 += 1.0
        k2 += 1.0
        k3 += 2.0
        k4 += 2.0
        k5 += 1.0
        k6 -= 1.0
        k7 += 2.0
        k8 += 2.0
        if abs(qk) + abs(pk) > _IG_BIG:
            pkm2 *= _IG_BIGINV
            pkm1 *= _IG_BIGINV
            qkm2 *= _IG_BIGINV
            qkm1 *= _IG_BIGINV
        if abs(qk) < _IG_BIGINV or abs(pk) < _IG_BIGINV:
            pkm2 *= _IG_BIG
            pkm1 *= _IG_BIG
            qkm2 *= _IG_BIG
            qkm1 *= _IG_BIG
    return ans if ok else NAN      # NaN: not converged (huge a, b near the mean)


def _ib_cf2(a: Float64, b: Float64, x: Float64, xc: Float64) -> Float64:
    # Cephes incbd: continued fraction #2, in z = x / (1 - x)
    var k1 = a
    var k2 = b - 1.0
    var k3 = a
    var k4 = a + 1.0
    var k5 = 1.0
    var k6 = a + b
    var k7 = a + 1.0
    var k8 = a + 2.0
    var pkm2 = 0.0
    var qkm2 = 1.0
    var pkm1 = 1.0
    var qkm1 = 1.0
    var z = x / xc
    var ans = 1.0
    var r = 1.0
    var thresh = 3.0 * _IG_EPS
    var ok = False
    for _ in range(20000):
        var xk = -(z * k1 * k2) / (k3 * k4)
        var pk = pkm1 + pkm2 * xk
        var qk = qkm1 + qkm2 * xk
        pkm2 = pkm1
        pkm1 = pk
        qkm2 = qkm1
        qkm1 = qk
        xk = (z * k5 * k6) / (k7 * k8)
        pk = pkm1 + pkm2 * xk
        qk = qkm1 + qkm2 * xk
        pkm2 = pkm1
        pkm1 = pk
        qkm2 = qkm1
        qkm1 = qk
        if qk != 0.0:
            r = pk / qk
        var t = 1.0
        if r != 0.0:
            t = abs((ans - r) / r)
            ans = r
        if t < thresh:
            ok = True
            break
        k1 += 1.0
        k2 -= 1.0
        k3 += 2.0
        k4 += 2.0
        k5 += 1.0
        k6 += 1.0
        k7 += 2.0
        k8 += 2.0
        if abs(qk) + abs(pk) > _IG_BIG:
            pkm2 *= _IG_BIGINV
            pkm1 *= _IG_BIGINV
            qkm2 *= _IG_BIGINV
            qkm1 *= _IG_BIGINV
        if abs(qk) < _IG_BIGINV or abs(pk) < _IG_BIGINV:
            pkm2 *= _IG_BIG
            pkm1 *= _IG_BIG
            qkm2 *= _IG_BIG
            qkm1 *= _IG_BIG
    return ans if ok else NAN      # NaN: not converged (huge a, b near the mean)


def _ib_bfrac(a: Float64, b: Float64, x: Float64, y: Float64) -> Float64:
    # Continued fraction BFRAC of DiDonato and Morris (1992), as Boost's ibeta_fraction2:
    # I_x(a, b) = x^a y^b / B(a, b) / f for a, b > 1 and x below the mean. a y - b x (which
    # cancels near the mean) is formed with FMAs from the exact x and y = 1 - x.
    var p = b * x
    var pe = b.fma(x, -p)                       # b x - p, exactly
    var lam1 = a.fma(y, -p) - pe + 1.0          # a y - b x + 1
    var f = a * lam1 / (a + 1.0)                # m = 0: (0, a (a y - b x + 1) / (a + 1))
    comptime tiny = 1.0e-300
    if f == 0.0:
        f = tiny
    var C = f
    var D = 0.0
    var m = 0.0
    var ok = False
    for _ in range(20000):
        m += 1.0
        var den = a + 2.0 * m - 1.0
        var aN = (a + m - 1.0) * (a + b + m - 1.0) * m * (b - m) * x * x / (den * den)
        var bN = m + m * (b - m) * x / den + (a + m) * (lam1 + m * (2.0 - x)) / (a + 2.0 * m + 1.0)
        D = bN + aN * D
        if D == 0.0:
            D = tiny
        C = bN + aN / C
        if C == 0.0:
            C = tiny
        D = 1.0 / D
        var delta = C * D
        f *= delta
        if abs(delta - 1.0) <= _IG_EPS:
            ok = True
            break
    return f if ok else NAN        # NaN: not converged (huge a, b near the mean)


def _incbet(aa: Float64, bb: Float64, xx: Float64) -> Float64:
    if _ig_isnan(aa) or _ig_isnan(bb) or _ig_isnan(xx):
        return NAN
    if aa < 0.0 or bb < 0.0 or xx < 0.0 or xx > 1.0:
        return NAN
    if (aa == 0.0 and bb == 0.0) or (aa == POS_INF and bb == POS_INF):
        return NAN
    if aa == 0.0 or bb == POS_INF:
        return 0.0 if xx == 0.0 else 1.0
    if bb == 0.0 or aa == POS_INF:
        return 1.0 if xx == 1.0 else 0.0
    if xx == 0.0:
        return 0.0
    if xx == 1.0:
        return 1.0
    if min(aa, bb) >= 1.0e7:
        return _ib_large(aa, bb, xx)
    var w = 1.0 - xx
    if bb * xx <= 1.0 and xx <= 0.95:
        return _ib_pseries(aa, bb, xx, w)
    var both_big = aa > 1.0 and bb > 1.0
    var flip: Bool
    if both_big:
        # Boost: swap when x is above the mean, with the sign of a - (a + b) x taken from
        # whichever of x, 1 - x is exact
        flip = (aa - (aa + bb) * xx) < 0.0 if aa < bb else ((aa + bb) * w - bb) < 0.0
    else:
        # small a or b: swap above the mean (Cephes), but not before (a + 1) / (a + b + 2),
        # which lies above the mean when a < b: in between, the swap would put the inexact
        # 1 - x into a continued fraction that is very sensitive to it (small a, large b)
        flip = xx > aa / (aa + bb) and xx > (aa + 1.0) / (aa + bb + 2.0)
    var a = bb if flip else aa
    var b = aa if flip else bb
    var x = w if flip else xx
    var xc = xx if flip else w
    var t: Float64
    if flip and b * x <= 1.0 and x <= 0.95:
        t = _ib_pseries(a, b, x, xc)
    elif both_big:
        t = _ib_prefactor(a, b, x, xc) / _ib_bfrac(a, b, x, xc)
    else:
        # Cephes picks the fraction by the sign of y; for x > 1/2 (where 1 - x is the exact
        # one) #2, which reads x only through x / (1 - x), avoids the rounded x near 1
        var y = x * (a + b - 2.0) - (a - 1.0)
        var cf = _ib_cf1(a, b, x) if (y < 0.0 and x <= 0.5) else _ib_cf2(a, b, x, xc) / xc
        t = _ib_prefactor(a, b, x, xc) * cf / a
    return 1.0 - t if flip else t


@always_inline
def vbetainc[w: Int](a: SIMD[DType.float64, w], b: SIMD[DType.float64, w],
                     x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    var r = SIMD[DType.float64, w]()
    comptime for l in range(w):
        r[l] = _incbet(a[l], b[l], x[l])
    return r
'''


def source() -> str:
    """Mojo source of the incomplete gamma / beta kernels."""
    return (SRC.replace("__STIRLING__", ", ".join(repr(c) for c in _STIRLING))
            .replace("__ZETA__", ", ".join(repr(z) for z in _ZETA)))
