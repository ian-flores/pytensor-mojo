# Many-chain HMC for eight schools that runs on the GPU: one GPU thread per chain. Each launch
# does one HMC transition for every chain (momentum draw, L leapfrog steps, accept / reject)
# with the chain states kept in device buffers, so the host only launches and, when it wants
# draws, copies positions back.
#   handle = es8hmc_init(n)
#   es8hmc_set_state(handle, q)                         q: n x 10 host array
#   es8hmc_step(handle, eps, L, iteration, seed, inv_mass)   inv_mass: 10 host values
#   es8hmc_get_state(handle, q)      es8hmc_get_accept(handle, acc)  (acc: n accept probabilities)
#   es8hmc_free(handle)
# float32 here; run_gpu_check.py derives the float64 variant (NVIDIA only).
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext, DeviceBuffer
from std.math import exp, log, sqrt
from std.memory.alloc import unsafe_alloc

comptime J = 8
comptime D = J + 2
comptime BLOCK = 256
comptime HALF_LOG_2PI = Float32(0.91893853320467274178)
comptime LOG_2_OVER_PI = Float32(-0.45158270528945486473)
comptime LOG5 = Float32(1.6094379124341003746)


@always_inline
def logp_grad(q: SIMD[DType.float32, 16], mut g: SIMD[DType.float32, 16]) -> Float32:
    var y = SIMD[DType.float32, 8](28, 8, -3, 7, -1, 1, 18, 12)
    var sigma = SIMD[DType.float32, 8](15, 10, 16, 11, 9, 11, 10, 18)
    var out = SIMD[DType.float32, 16](0)
    var mu = q[0]
    var s = q[1]
    var tau = exp(s)
    var lp = Float32(-0.5) * (mu / 5) * (mu / 5) - LOG5 - HALF_LOG_2PI
    var g_mu = -mu / 25
    var zt = tau / 5
    lp += LOG_2_OVER_PI - LOG5 - log(Float32(1) + zt * zt) + s
    var g_tau = Float32(-2) * tau / (Float32(25) + tau * tau)
    comptime for j in range(J):
        var tt = q[2 + j]
        var sj = sigma[j]
        var r = y[j] - mu - tau * tt
        var w = r / (sj * sj)
        lp += Float32(-0.5) * tt * tt - HALF_LOG_2PI
        lp += Float32(-0.5) * r * w - log(sj) - HALF_LOG_2PI
        g_mu += w
        g_tau += w * tt
        out[2 + j] = -tt + tau * w
    out[0] = g_mu
    out[1] = g_tau * tau + 1
    g = out
    return lp


@always_inline
def uniform(a: UInt32, b: UInt32, c: UInt32, d: UInt32) -> Float32:
    # counter-based: hash (seed, iteration, chain, stream) to a float in (0, 1)
    var x = a * 0x9E3779B1 + b
    x = (x ^ (x >> 16)) * 0x85EBCA6B
    x = (x + c) * 0xC2B2AE35
    x = (x ^ (x >> 13)) * 0x27D4EB2F
    x = (x + d) * 0x165667B1
    x = x ^ (x >> 16)
    x = x * 0x9E3779B1
    x = x ^ (x >> 15)
    return (Float32(x >> 8) + Float32(0.5)) * Float32(5.9604644775390625e-08)


@always_inline
def std_normal(u: Float32) -> Float32:
    # Inverse normal CDF (Acklam's rational approximation, relative error about 1e-9): needs
    # only log and sqrt. Box-Muller would need cos, which Mojo lacks in float64 on NVIDIA GPUs.
    var q = u - Float32(0.5)
    if q > Float32(-0.47575) and q < Float32(0.47575):
        var r = q * q
        return (((((Float32(-39.69683028665376) * r + Float32(220.9460984245205)) * r + Float32(-275.9285104469687)) * r
                  + Float32(138.3577518672690)) * r + Float32(-30.66479806614716)) * r + Float32(2.506628277459239)) * q / (
            ((((Float32(-54.47609879822406) * r + Float32(161.5858368580409)) * r + Float32(-155.6989798598866)) * r
              + Float32(66.80131188771972)) * r + Float32(-13.28068155288572)) * r + Float32(1))
    var t = u if q < 0 else Float32(1) - u
    var r = sqrt(Float32(-2) * log(t))
    var x = (((((Float32(-0.007784894002430293) * r + Float32(-0.3223964580411365)) * r + Float32(-2.400758277161838)) * r
               + Float32(-2.549732539343734)) * r + Float32(4.374664141464968)) * r + Float32(2.938163982698783)) / (
        (((Float32(0.007784695709041462) * r + Float32(0.3224671290700398)) * r + Float32(2.445134137142996)) * r
          + Float32(3.754408661907416)) * r + Float32(1))
    return x if q < 0 else -x


def init_kernel(qb: Pointer[Float32, MutAnyOrigin], lpb: Pointer[Float32, MutAnyOrigin], n: Int32):
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    if c >= Int(n):
        return
    var q = SIMD[DType.float32, 16](0)
    comptime for k in range(D):
        q[k] = qb[unsafe_offset=c * D + k]
    var g = SIMD[DType.float32, 16](0)
    lpb[unsafe_offset=c] = logp_grad(q, g)


def hmc_kernel(
    qb: Pointer[Float32, MutAnyOrigin],
    lpb: Pointer[Float32, MutAnyOrigin],
    accb: Pointer[Float32, MutAnyOrigin],
    minv: Pointer[Float32, MutAnyOrigin],
    eps0: Float32,
    n_leap: Int32,
    iteration: UInt32,
    seed: UInt32,
    n: Int32,
):
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    if c >= Int(n):
        return
    var cu = UInt32(c)
    var q = SIMD[DType.float32, 16](0)
    var mi = SIMD[DType.float32, 16](1)
    comptime for k in range(D):
        q[k] = qb[unsafe_offset=c * D + k]
        mi[k] = minv[unsafe_offset=k]
    var q0 = q
    var g = SIMD[DType.float32, 16](0)
    var lp0 = logp_grad(q, g)
    # momentum p ~ N(0, 1 / minv)
    var p = SIMD[DType.float32, 16](0)
    comptime for k in range(D):
        p[k] = std_normal(uniform(seed, iteration, cu, UInt32(k))) / sqrt(mi[k])
    var h0 = -lp0 + Float32(0.5) * (p * p * mi).reduce_add()
    # step size jittered per chain and iteration, so no chain sits on a resonant trajectory
    var eps = eps0 * (Float32(0.8) + Float32(0.4) * uniform(seed, iteration, cu, 100))
    var lp = lp0
    p = p + g * (Float32(0.5) * eps)
    for i in range(Int(n_leap)):
        q = q + p * mi * eps
        lp = logp_grad(q, g)
        if i + 1 < Int(n_leap):
            p = p + g * eps
    p = p + g * (Float32(0.5) * eps)
    var h1 = -lp + Float32(0.5) * (p * p * mi).reduce_add()
    var dh = h0 - h1
    var a = Float32(0)
    if dh == dh:  # NaN (a divergent trajectory) is rejected
        a = Float32(1) if dh >= 0 else exp(dh)
    accb[unsafe_offset=c] = a
    if uniform(seed, iteration, cu, 101) < a:
        lpb[unsafe_offset=c] = lp
    else:
        q = q0
    comptime for k in range(D):
        qb[unsafe_offset=c * D + k] = q[k]


struct State(Movable):
    var ctx: DeviceContext
    var qb: DeviceBuffer[DType.float32]
    var lb: DeviceBuffer[DType.float32]
    var ab: DeviceBuffer[DType.float32]
    var mb: DeviceBuffer[DType.float32]
    var n: Int

    def __init__(out self, n: Int) raises:
        self.ctx = DeviceContext()
        self.qb = self.ctx.enqueue_create_buffer[DType.float32](n * D)
        self.lb = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.ab = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.mb = self.ctx.enqueue_create_buffer[DType.float32](D)
        self.n = n


@export
def es8hmc_init(n: Int32) abi("C") -> Int:
    try:
        var p = unsafe_alloc[State](1)
        p.unsafe_write(State(Int(n)))
        return Int(p)
    except:
        return 0


@export
def es8hmc_set_state(handle: Int, q: Pointer[Float32, MutAnyOrigin]) abi("C") -> Int32:
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    var n = st[].n
    try:
        st[].qb.enqueue_copy_from(q)
        st[].ctx.enqueue_function[init_kernel](st[].qb.unsafe_ptr(), st[].lb.unsafe_ptr(), Int32(n),
                                               grid_dim=(n + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def es8hmc_step(handle: Int, eps: Float32, n_leap: Int32, iteration: UInt32, seed: UInt32,
                inv_mass: Pointer[Float32, MutAnyOrigin]) abi("C") -> Int32:
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    var n = st[].n
    try:
        st[].mb.enqueue_copy_from(inv_mass)
        st[].ctx.enqueue_function[hmc_kernel](
            st[].qb.unsafe_ptr(), st[].lb.unsafe_ptr(), st[].ab.unsafe_ptr(), st[].mb.unsafe_ptr(),
            eps, n_leap, iteration, seed, Int32(n), grid_dim=(n + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        return 0
    except:
        return 1


@export
def es8hmc_get_state(handle: Int, q: Pointer[Float32, MutAnyOrigin]) abi("C") -> Int32:
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    try:
        st[].qb.enqueue_copy_to(q)
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def es8hmc_get_accept(handle: Int, acc: Pointer[Float32, MutAnyOrigin]) abi("C") -> Int32:
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    try:
        st[].ab.enqueue_copy_to(acc)
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def es8hmc_free(handle: Int) abi("C"):
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    st.unsafe_deinit_pointee()
    st.unsafe_free()
