"""40-digit Decimal references for lgamma and digamma (x > 0), independent of scipy and libm.

Shift x up to y >= 30 with the recurrences, then use the Stirling / asymptotic series with
exact Bernoulli numbers through B_40. Truncation error at y >= 30 is below 1e-40.
"""
import itertools
import math
from decimal import Decimal, getcontext, localcontext
from fractions import Fraction

getcontext().prec = 45


def _bernoulli(nmax):
    # Akiyama-Tanigawa; returns B_0..B_nmax as Fractions (B_1 = +1/2 convention unused here)
    B = []
    a = [Fraction(0)] * (nmax + 1)
    for m in range(nmax + 1):
        a[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        B.append(a[0])
    return B


_B = _bernoulli(40)
_B2K = [(k, Decimal(_B[2 * k].numerator) / Decimal(_B[2 * k].denominator)) for k in range(1, 21)]
_HALF_LN_2PI = (Decimal(2) * Decimal("3.14159265358979323846264338327950288419716939937510")).ln() / 2
SHIFT = 30


def lgamma_dec(x: float) -> float:
    y = Decimal(x)
    acc = Decimal(0)
    while y < SHIFT:          # lgamma(y) = lgamma(y + 1) - ln(y)
        acc += y.ln()
        y += 1
    s = (y - Decimal("0.5")) * y.ln() - y + _HALF_LN_2PI
    for k, b in _B2K:
        s += b / (2 * k * (2 * k - 1) * y ** (2 * k - 1))
    return float(s - acc)


def psi_dec(x: float) -> float:
    y = Decimal(x)
    acc = Decimal(0)
    while y < SHIFT:          # psi(y) = psi(y + 1) - 1/y
        acc += 1 / y
        y += 1
    s = y.ln() - 1 / (2 * y)
    for k, b in _B2K:
        s -= b / (2 * k * y ** (2 * k))
    return float(s - acc)


_PI = Decimal("3.14159265358979323846264338327950288419716939937510")


def _sincos_pi(x: Decimal):
    """sin(pi x), cos(pi x) by reducing x mod 2 exactly, then Taylor series."""
    r = x % 2
    if r > 1:
        r -= 2
    t = _PI * r
    s, c, term_s, term_c = Decimal(0), Decimal(0), t, Decimal(1)
    for n in range(60):
        s += term_s
        c += term_c
        term_s *= -t * t / ((2 * n + 2) * (2 * n + 3))
        term_c *= -t * t / ((2 * n + 1) * (2 * n + 2))
    return s, c


def _psi_dec_pos(y):
    acc = Decimal(0)
    while y < SHIFT:
        acc += 1 / y
        y += 1
    s = y.ln() - 1 / (2 * y)
    for k, b in _B2K:
        s -= b / (2 * k * y ** (2 * k))
    return s - acc


def _lgamma_dec_pos(y):
    # lgamma(y) = lgamma(y + n) - ln(y (y + 1) ... (y + n - 1)); one ln of the product
    prod = Decimal(1)
    while y < SHIFT:
        prod *= y
        y += 1
    acc = prod.ln()
    s = (y - Decimal("0.5")) * y.ln() - y + _HALF_LN_2PI
    for k, b in _B2K:
        s += b / (2 * k * (2 * k - 1) * y ** (2 * k - 1))
    return s - acc


def psi_dec_any(x: float) -> float:
    """Digamma for any non-pole x: reflection psi(x) = psi(1 - x) - pi cos(pi x)/sin(pi x)."""
    d = Decimal(x)
    if d > 0:
        return float(_psi_dec_pos(d))
    s, c = _sincos_pi(d)
    return float(_psi_dec_pos(1 - d) - _PI * c / s)


def lgamma_dec_any(x: float) -> float:
    """log|Gamma(x)| for any non-pole x: lgamma(x) = ln(pi / |sin(pi x)|) - lgamma(1 - x)."""
    d = Decimal(x)
    if d > 0:
        return float(_lgamma_dec_pos(d))
    s, _ = _sincos_pi(d)
    return float((_PI / abs(s)).ln() - _lgamma_dec_pos(1 - d))


def erfc_dec(x: float) -> float:
    """erfc for x >= 1 via the Laplace continued fraction, evaluated backward in Decimal.

    erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...)))))
    """
    d = Decimal(x)
    assert d >= 1
    f = d
    for n in range(400, 0, -1):
        f = d + Decimal(n) / 2 / f
    return float((-(d * d)).exp() / _PI.sqrt() / f)


def erfc_dec_any(x: float) -> float:
    """erfc for any x: continued fraction for |x| >= 1, Taylor series of erf for |x| < 1,
    and erfc(-x) = 2 - erfc(x)."""
    d = Decimal(x)
    if d >= 1:
        return erfc_dec(x)
    if d <= -1:
        return float(2 - Decimal(erfc_dec(-x)))  # erfc(-x) in (1, 2): absolute error is tiny
    s, term, n = Decimal(0), d, 0
    while abs(term) > Decimal(10) ** -44:
        s += term / (2 * n + 1)
        n += 1
        term *= -d * d / n
    return float(1 - 2 / _PI.sqrt() * s)


# ---- Phase 7 references (Decimal-valued, for ulp measurement) ---------------------------
_TINY = Decimal("1e-5")


def exp_D(x: float) -> Decimal:
    return Decimal(x).exp()


def log_D(x: float) -> Decimal:
    return Decimal(x).ln()


def log1p_D(x: float) -> Decimal:
    d = Decimal(x)
    if abs(d) < _TINY:              # 1 + x would need hundreds of digits for tiny x
        s, term, n = Decimal(0), d, 1
        while abs(term) > abs(d) * Decimal(10) ** -42:
            s += term / n
            n += 1
            term *= -d
        return s
    return (1 + d).ln()


def expm1_D(x: float) -> Decimal:
    d = Decimal(x)
    if abs(d) < _TINY:
        s, term, n = Decimal(0), d, 1
        while abs(term) > abs(d) * Decimal(10) ** -42:
            s += term
            n += 1
            term *= d / n
        return s
    return d.exp() - 1


def lgamma_D(x: float) -> Decimal:
    d = Decimal(x)
    if d > 0:
        return _lgamma_dec_pos(d)
    s, _ = _sincos_pi(d)
    return (_PI / abs(s)).ln() - _lgamma_dec_pos(1 - d)


# ---- Phase 10 references: erf, erfc, erfcx, psi (Decimal-valued) ------------------------
def _erf_taylor_D(d: Decimal) -> Decimal:
    """erf by its Taylor series, for |d| <= 3, carried at 62 digits (the terms peak near e^9)."""
    with localcontext() as ctx:
        ctx.prec = 62
        s, term, n = Decimal(0), d, 0
        while abs(term) > abs(d) * Decimal(10) ** -60:
            s += term / (2 * n + 1)
            n += 1
            term *= -d * d / n
        return 2 / _PI_75.sqrt() * s


def _erfc_cf_D(d: Decimal) -> Decimal:
    """erfc for d >= 3 by the Laplace continued fraction (backward, enough terms for 40 digits)."""
    nterms = 40 + int(1600 / min(float(d), 1e3) ** 2)   # measured: 160 terms reach 1e-42 at d = 3
    f = d
    for n in range(nterms, 0, -1):
        f = d + Decimal(n) / 2 / f
    return (-(d * d)).exp() / _PI.sqrt() / f


def _erfcx_cf_D(d: Decimal) -> Decimal:
    nterms = 40 + int(1600 / min(float(d), 1e3) ** 2)   # measured: 160 terms reach 1e-42 at d = 3
    f = d
    for n in range(nterms, 0, -1):
        f = d + Decimal(n) / 2 / f
    return 1 / _PI.sqrt() / f


_PI_75 = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286")


def erfc_D(x: float) -> Decimal:
    return _erfc_any_D(Decimal(x))


def _erfc_any_D(d: Decimal) -> Decimal:
    if d >= 3:
        return _erfc_cf_D(d)
    if d <= -3:
        return 2 - _erfc_cf_D(-d)
    with localcontext() as ctx:
        ctx.prec = 62
        return +(1 - _erf_taylor_D(d))


def erf_D(x: float) -> Decimal:
    d = Decimal(x)
    if abs(d) < 3:
        return _erf_taylor_D(d)
    r = 1 - _erfc_cf_D(abs(d))
    return r if d > 0 else -r


def erfcx_D(x: float) -> Decimal:
    """exp(x^2) erfc(x)."""
    d = Decimal(x)
    if d >= 3:
        return _erfcx_cf_D(d)
    return (d * d).exp() * erfc_D(x)


def psi_D(x: float) -> Decimal:
    d = Decimal(x)
    if d > 0:
        return _psi_dec_pos(d)
    s, c = _sincos_pi(d)
    return _psi_dec_pos(1 - d) - _PI * c / s


# ---- Bessel I_n, trigamma, gamma, exp2, erfinv, erfcinv references (Decimal-valued) ------
def _bessel_i_taylor_D(n: int, d: Decimal) -> Decimal:
    """I_n(d) = sum (d/2)^(2k+n) / (k! (k+n)!) for d >= 0. All terms are positive, so the sum
    keeps the working precision; used for d <= 60 (about 200 terms)."""
    with localcontext() as ctx:
        ctx.prec = 60
        y = d * d / 4
        term = (d / 2) ** n
        for j in range(1, n + 1):
            term /= j
        s, k = Decimal(0), 0
        while True:
            s += term
            k += 1
            term *= y / (k * (k + n))
            if term < s * Decimal(10) ** -55:
                return s + term


def _bessel_ie_asym_D(n: int, d: Decimal) -> Decimal:
    """exp(-d) I_n(d) for d > 60 by the asymptotic series
    1/sqrt(2 pi d) sum_k (-1)^k prod_{j=1..k} (4n^2 - (2j-1)^2) / (k! (8d)^k).
    Summed to its smallest term; the truncation error and the omitted exp(-2d) term are below
    exp(-120) relative."""
    with localcontext() as ctx:
        ctx.prec = 60
        mu = 4 * n * n
        s, term, k = Decimal(0), Decimal(1), 0
        while True:
            s += term
            k += 1
            nxt = -term * (mu - (2 * k - 1) ** 2) / (k * 8 * d)
            if abs(nxt) >= abs(term) or abs(nxt) < abs(s) * Decimal(10) ** -55:
                break
            term = nxt
        return s / (2 * _PI_75 * d).sqrt()


def bessel_ie_D(n: int, x: float) -> Decimal:
    """exp(-|x|) I_n(x) (scipy.special.ive for integer order n >= 0)."""
    d = Decimal(x)
    a = abs(d)
    if a == 0:
        return Decimal(1) if n == 0 else Decimal(0)
    if a <= 60:
        with localcontext() as ctx:
            ctx.prec = 60
            r = _bessel_i_taylor_D(n, a) * (-a).exp()
    else:
        r = _bessel_ie_asym_D(n, a)
    return -r if (d < 0 and n % 2 == 1) else r


def bessel_i_D(n: int, x: float) -> Decimal:
    """I_n(x) for integer n >= 0 (may exceed the double range; the caller compares to inf)."""
    d = Decimal(x)
    a = abs(d)
    if a <= 60:
        r = _bessel_i_taylor_D(n, a)
    else:
        with localcontext() as ctx:
            ctx.prec = 60
            r = _bessel_ie_asym_D(n, a) * a.exp()
    return -r if (d < 0 and n % 2 == 1) else r


def _trigamma_dec_pos(y: Decimal) -> Decimal:
    # psi_1(y) = psi_1(y + 1) + 1/y^2; asymptotic 1/y + 1/(2y^2) + sum B_2k / y^(2k+1) at y >= 30
    acc = Decimal(0)
    while y < SHIFT:
        acc += 1 / (y * y)
        y += 1
    s = 1 / y + 1 / (2 * y * y)
    for k, b in _B2K:
        s += b / y ** (2 * k + 1)
    return s + acc


def trigamma_D(x: float) -> Decimal:
    """psi_1(x) = polygamma(1, x); x <= 0 by reflection psi_1(x) = pi^2 / sin^2(pi x) - psi_1(1 - x)."""
    d = Decimal(x)
    if d > 0:
        return _trigamma_dec_pos(d)
    s, _ = _sincos_pi(d)
    return _PI * _PI / (s * s) - _trigamma_dec_pos(1 - d)


def gamma_D(x: float) -> Decimal:
    """Gamma(x); x <= 0 by reflection Gamma(x) = pi / (sin(pi x) Gamma(1 - x))."""
    d = Decimal(x)
    if d > 0:
        return _lgamma_dec_pos(d).exp()
    s, _ = _sincos_pi(d)
    return _PI / (s * _lgamma_dec_pos(1 - d).exp())


def exp2_D(x: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        return (Decimal(x) * Decimal(2).ln()).exp()


def _erfc_newton_D(z: Decimal, x0: float) -> Decimal:
    """Solve erfc(x) = z (0 < z < 2) by Newton's method in Decimal from a double guess."""
    with localcontext() as ctx:
        ctx.prec = 62
        x = Decimal(x0)
        c = 2 / _PI_75.sqrt()
        for _ in range(60):
            dx = (_erfc_any_D(x) - z) / (c * (-(x * x)).exp())
            x += dx
            if abs(dx) <= abs(x) * Decimal(10) ** -50 or dx == 0:
                return x
        raise RuntimeError(f"erfc Newton did not converge for z={z}")


def erfcinv_D(z: float) -> Decimal:
    """Inverse of erfc on (0, 2)."""
    import scipy.special as _sp
    d = Decimal(z)
    if d == 1:
        return Decimal(0)
    if d == 0 or d == 2:
        return Decimal("Infinity") if d == 0 else Decimal("-Infinity")
    x0 = float(_sp.erfcinv(z))
    if not math.isfinite(x0):
        x0 = 27.0 if z < 1 else -27.0
    return _erfc_newton_D(d, x0)


def erfinv_D(y: float) -> Decimal:
    """Inverse of erf on (-1, 1): erfinv(y) = erfcinv(1 - y), with 1 - y exact in Decimal."""
    import scipy.special as _sp
    d = Decimal(y)
    if d == 0:
        return Decimal(0)
    if abs(d) == 1:
        return Decimal("Infinity") if d > 0 else Decimal("-Infinity")
    if abs(d) < Decimal("1e-5"):
        # erfinv(y) = (sqrt(pi)/2)(y + pi y^3/12 + 7 pi^2 y^5/480 + ...); the omitted y^7 term is
        # below 1e-30 relative here
        with localcontext() as ctx:
            ctx.prec = 60
            p = _PI_75
            return p.sqrt() / 2 * (d + p * d ** 3 / 12 + 7 * p * p * d ** 5 / 480)
    x0 = float(_sp.erfinv(y))
    return _erfc_newton_D(1 - d, x0)


def polygamma_D(n: int, x: float) -> Decimal:
    """polygamma(n, x) = (-1)^(n+1) n! zeta(n + 1, x) for integer n >= 1 and non-pole x: the
    terms (x + k)^-(n+1) summed directly up to y = x + K >= n + 60, then the Euler-Maclaurin
    tail with exact Bernoulli numbers through B_40 (truncation below 1e-40 relative)."""
    with localcontext() as ctx:
        ctx.prec = 60
        s = n + 1
        y = Decimal(x)
        acc = Decimal(0)
        while y < s + 60:
            acc += 1 / y ** s
            y += 1
        tail = 1 / ((s - 1) * y ** (s - 1)) + 1 / (2 * y ** s)
        rise = Decimal(s)          # s (s + 1) ... (s + 2j - 2)
        fact = Decimal(2)          # (2j)!
        for j, b in _B2K:
            tail += b / fact * rise / y ** (s + 2 * j - 1)
            rise *= (s + 2 * j - 1) * (s + 2 * j)
            fact *= (2 * j + 1) * (2 * j + 2)
        f = 1
        for k in range(2, n + 1):
            f *= k
        r = f * (acc + tail)
        return r if n % 2 == 1 else -r


# ---- Issue #20 references: regularized incomplete gamma P, Q and beta I_x(a, b) --------
def _extra_digits(*vals) -> int:
    # 1 - P (or 1 - I) cancels to about min(a, b) relative for tiny parameters: carry those digits
    m = min(vals)
    return 0 if m >= 1 else int(-math.log10(m)) + 5


def _ig_prefac_D(a: Decimal, x: Decimal) -> Decimal:
    return (a * x.ln() - x - _lgamma_dec_pos(a)).exp()        # x^a e^-x / Gamma(a)


def _ig_series_D(a: Decimal, x: Decimal) -> Decimal:
    # P(a, x) = x^a e^-x / Gamma(a) * sum_n x^n / (a (a + 1) ... (a + n))
    term = 1 / a
    s, n = term, a
    eps = Decimal(10) ** -(getcontext().prec + 2)
    while term > s * eps:
        n += 1
        term *= x / n
        s += term
    return s * _ig_prefac_D(a, x)


def _ig_cf_D(a: Decimal, x: Decimal) -> Decimal:
    # Q(a, x) by the Legendre continued fraction, modified Lentz (x >= a + 1)
    tiny = Decimal("1e-400")
    eps = Decimal(10) ** -(getcontext().prec - 3)
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    i = 0
    while True:
        i += 1
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = d if d != 0 else tiny
        c = b + an / c
        c = c if c != 0 else tiny
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    return h * _ig_prefac_D(a, x)


def _gammainc_PQ_D(a: float, x: float):
    """(P, Q) at 60+ digits (more for tiny a, where 1 - P cancels)."""
    with localcontext() as ctx:
        ctx.prec = 60 + _extra_digits(a)
        A, X = Decimal(a), Decimal(x)
        if x == 0:
            return Decimal(0), Decimal(1)
        if X < A + 1:
            p = _ig_series_D(A, X)
            return +p, +(1 - p)
        q = _ig_cf_D(A, X)
        return +(1 - q), +q


def gammainc_D(a: float, x: float) -> Decimal:
    return _gammainc_PQ_D(a, x)[0]


def gammaincc_D(a: float, x: float) -> Decimal:
    return _gammainc_PQ_D(a, x)[1]


def _ib_cf_D(a: Decimal, b: Decimal, x: Decimal) -> Decimal:
    # I_x(a, b) = x^a (1-x)^b / (a B(a, b)) * CF (Numerical Recipes betacf, modified Lentz)
    tiny = Decimal("1e-400")
    eps = Decimal(10) ** -(getcontext().prec - 3)
    qab, qap, qam = a + b, a + 1, a - 1
    c = Decimal(1)
    d = 1 - qab * x / qap
    d = 1 / (d if d != 0 else tiny)
    h = d
    m = 0
    while True:
        m += 1
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if d != 0 else tiny)
        c = 1 + aa / c
        c = c if c != 0 else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if d != 0 else tiny)
        c = 1 + aa / c
        c = c if c != 0 else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    lbeta = _lgamma_dec_pos(a) + _lgamma_dec_pos(b) - _lgamma_dec_pos(a + b)
    return (a * x.ln() + b * (1 - x).ln() - lbeta).exp() / a * h


def betainc_D(a: float, b: float, x: float) -> Decimal:
    """I_x(a, b) for a, b > 0, 0 <= x <= 1, at 60+ digits."""
    if x == 0 or x == 1:
        return Decimal(x)
    with localcontext() as ctx:
        ctx.prec = 60 + _extra_digits(a, b)
        A, B, X = Decimal(a), Decimal(b), Decimal(x)
        if X > (A + 1) / (A + B + 2):
            return +(1 - _ib_cf_D(B, A, 1 - X))
        return +_ib_cf_D(A, B, X)


# ---- Issue #21 references: Owen's T and the Gauss hypergeometric function 2F1 ----------
_TS_CACHE = {}


def _tanh_sinh_nodes(step_inv: int = 16, tmax: float = 4.5):
    """Tanh-sinh rule on [0, 1] at the current precision: [(u, 1 - u, weight)], with
    u = 1 / (1 + exp(-pi sinh t)) and both u and 1 - u formed without cancellation."""
    key = (step_inv, tmax, getcontext().prec)
    if key not in _TS_CACHE:
        pi = _PI_75
        nodes = []
        h = Decimal(1) / step_inv
        for k in range(-int(tmax * step_inv), int(tmax * step_inv) + 1):
            t = k * h
            et = t.exp()
            sh, ch = (et - 1 / et) / 2, (et + 1 / et) / 2
            e = (pi * sh).exp()
            u, v = e / (1 + e), 1 / (1 + e)            # u = 1 - v
            nodes.append((u, v, h * pi * ch * u * v))
        _TS_CACHE[key] = nodes
    return _TS_CACHE[key]


def _ts_integral(f, lo: Decimal, hi: Decimal, step_inv: int = 16) -> Decimal:
    L = hi - lo
    s = Decimal(0)
    for u, v, w in _tanh_sinh_nodes(step_inv):
        x = lo + L * u if u <= Decimal("0.5") else hi - L * v
        s += w * f(x)
    return L * s


def _ts_split(f, lo: Decimal, hi: Decimal, cuts, step_inv: int) -> Decimal:
    pts = [lo] + sorted(c for c in cuts if lo < c < hi) + [hi]
    return sum(_ts_integral(f, p, q, step_inv) for p, q in itertools.pairwise(pts))


def owens_t_D(h: float, a: float, step_inv: int = 16) -> Decimal:
    """Owen's T(h, a) = exp(-h^2/2) / (2 pi) * [int_0^min(a,1) exp(-h^2 x^2/2) / (1 + x^2) dx
    + int_(1/a)^1 exp(-h^2 / (2 y^2)) / (1 + y^2) dy  (a > 1, from x = 1/y)], by tanh-sinh
    quadrature at 45 digits. Both integrands are positive, so tiny results keep their
    relative accuracy (no reflection formula, no cancellation)."""
    with localcontext() as ctx:
        ctx.prec = 45
        H, A = Decimal(h), abs(Decimal(a))
        if A == 0:
            return Decimal(0)
        hh = H * H / 2
        # split each range where its integrand turns over (x ~ 1/|h|, y ~ |h|), so tanh-sinh
        # sees smooth pieces even when that scale is far below the interval length
        ah = abs(H)
        s = _ts_split(lambda x: (-hh * x * x).exp() / (1 + x * x), Decimal(0), min(A, Decimal(1)),
                      [Decimal(2) ** k / ah for k in range(-1, 4)] if ah > 0 else [], step_inv)
        if A > 1:
            s += _ts_split(lambda y: (-hh / (y * y)).exp() / (1 + y * y), 1 / A, Decimal(1),
                           [ah * Decimal(2) ** k for k in range(-2, 4)], step_inv)
        r = (-hh).exp() / (2 * _PI_75) * s
        return +(r if a > 0 else -r)


def _hyp_series_D(a: Decimal, b: Decimal, c: Decimal, w: Decimal):
    """sum_n (a)_n (b)_n / ((c)_n n!) w^n for 0 <= |w| < 1; returns (sum, largest |term|)."""
    eps = Decimal(10) ** -(getcontext().prec - 2)
    s, term, n, big = Decimal(1), Decimal(1), 0, Decimal(1)
    while True:
        r = (a + n) * (b + n) * w / ((c + n) * (n + 1))
        term *= r
        n += 1
        s += term
        big = max(big, abs(term))
        if term == 0 or (abs(term) <= eps * abs(s) and abs(r) < 1):
            return s, big


def hyp2f1_D(a: float, b: float, c: float, z: float) -> Decimal:
    """2F1(a, b; c; z) for z < 1 (c not a non-positive integer unless the series ends first):
    the defining series for 0 <= z < 1, Pfaff's transformation (1 - z)^-a 2F1(a, c - b; c;
    z / (z - 1)) for z < 0 (exact in Decimal), so the series argument is in [0, 1). Carried at
    50 digits plus the digits lost to cancellation between terms (rerun when terms exceed
    the sum)."""
    return _hyp2f1_dec(Decimal(a), Decimal(b), Decimal(c), Decimal(z), 50)


def _hyp2f1_dec(A: Decimal, B: Decimal, C: Decimal, Z: Decimal, digits: int) -> Decimal:
    """hyp2f1_D at Decimal arguments, good to about `digits` significant digits."""
    prec = digits
    for _ in range(3):
        with localcontext() as ctx:
            ctx.prec = prec
            if Z < 0:
                s, big = _hyp_series_D(A, C - B, C, Z / (Z - 1))
                pref = (-A * (1 - Z).ln()).exp()
            else:
                s, big = _hyp_series_D(A, B, C, Z)
                pref = Decimal(1)
            lost = 0 if s == 0 else max(0, int((big / abs(s)).log10()))
            if lost <= prec - (digits - 5):
                return +(pref * s)
            prec = digits + lost + 5
    return +(pref * s)


def hyp2f1_cond(a: float, b: float, c: float, z: float) -> float:
    """Condition number of 2F1 at (a, b, c, z): max over the four arguments p of
    |p dF/dp| / |F| (central differences with relative step 1e-25 at 80 digits). A result
    computed from arguments perturbed by a relative eps each is off by up to about
    cond * eps; algorithms that form c - b, z / (z - 1) and the like in float64 cannot do much
    better near the zeros of 2F1, where cond is large."""
    args = [Decimal(v) for v in (a, b, c, z)]
    with localcontext() as ctx:
        ctx.prec = 100
        f0 = _hyp2f1_dec(*args, 80)
        if f0 == 0:
            return math.inf
        h, worst = Decimal("1e-25"), 0.0
        for j in range(4):
            if args[j] == 0:
                continue
            up, dn = list(args), list(args)
            up[j] = args[j] * (1 + h)
            dn[j] = args[j] * (1 - h)
            d = (_hyp2f1_dec(*up, 80) - _hyp2f1_dec(*dn, 80)) / (2 * h)
            worst = max(worst, float(abs(d / f0)))
        return worst
