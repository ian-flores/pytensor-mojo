# Batched eight-schools logp + grad on a GPU behind a C ABI, so a host sampler can call it
# once per step without starting a process. The device context and buffers live in a heap
# State between calls.
#   handle = es8gpu_init(n)                       n points per call
#   es8gpu_eval(handle, q, lp, g) -> 0            q: n x 10, lp: n, g: n x 10 (host arrays)
#   es8gpu_free(handle)
# float32 here; run_gpu_check.py derives the float64 variant (NVIDIA only).
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext, DeviceBuffer
from std.math import exp, log
from std.memory.alloc import unsafe_alloc

comptime J = 8
comptime D = J + 2
comptime BLOCK = 256
comptime BYTES = 4
comptime HALF_LOG_2PI = Float32(0.91893853320467274178)
comptime LOG_2_OVER_PI = Float32(-0.45158270528945486473)
comptime LOG5 = Float32(1.6094379124341003746)



def kernel(q: Pointer[Float32, MutAnyOrigin], lp_out: Pointer[Float32, MutAnyOrigin], g: Pointer[Float32, MutAnyOrigin], n: Int32):
    var p = Int(block_idx.x * block_dim.x + thread_idx.x)
    if p >= Int(n):
        return
    var y = SIMD[DType.float32, 8](28, 8, -3, 7, -1, 1, 18, 12)
    var sigma = SIMD[DType.float32, 8](15, 10, 16, 11, 9, 11, 10, 18)
    var base = p * D
    var mu = q[unsafe_offset=base]
    var s = q[unsafe_offset=base + 1]
    var tau = exp(s)
    var lp = Float32(-0.5) * (mu / 5) * (mu / 5) - LOG5 - HALF_LOG_2PI
    var g_mu = -mu / 25
    var zt = tau / 5
    lp += LOG_2_OVER_PI - LOG5 - log(Float32(1) + zt * zt) + s
    var g_tau = Float32(-2) * tau / (Float32(25) + tau * tau)
    comptime for j in range(J):
        var tt = q[unsafe_offset=base + 2 + j]
        var sj = sigma[j]
        var r = y[j] - mu - tau * tt
        var w = r / (sj * sj)
        lp += Float32(-0.5) * tt * tt - HALF_LOG_2PI
        lp += Float32(-0.5) * r * w - log(sj) - HALF_LOG_2PI
        g_mu += w
        g_tau += w * tt
        g[unsafe_offset=base + 2 + j] = -tt + tau * w
    g[unsafe_offset=base] = g_mu
    g[unsafe_offset=base + 1] = g_tau * tau + 1
    lp_out[unsafe_offset=p] = lp



struct State(Movable):
    var ctx: DeviceContext
    var qb: DeviceBuffer[DType.float32]
    var lb: DeviceBuffer[DType.float32]
    var gb: DeviceBuffer[DType.float32]
    var n: Int

    def __init__(out self, n: Int) raises:
        self.ctx = DeviceContext()
        self.qb = self.ctx.enqueue_create_buffer[DType.float32](n * D)
        self.lb = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.gb = self.ctx.enqueue_create_buffer[DType.float32](n * D)
        self.n = n


@export
def es8gpu_init(n: Int32) abi("C") -> Int:
    try:
        var p = unsafe_alloc[State](1)
        p.unsafe_write(State(Int(n)))
        return Int(p)
    except:
        return 0


@export
def es8gpu_eval(
    handle: Int,
    q: Pointer[Float32, MutAnyOrigin],
    lp: Pointer[Float32, MutAnyOrigin],
    g: Pointer[Float32, MutAnyOrigin],
) abi("C") -> Int32:
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    var n = st[].n
    try:
        st[].qb.enqueue_copy_from(q)
        st[].ctx.enqueue_function[kernel](st[].qb.unsafe_ptr(), st[].lb.unsafe_ptr(), st[].gb.unsafe_ptr(),
                                          Int32(n), grid_dim=(n + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        st[].lb.enqueue_copy_to(lp)
        st[].gb.enqueue_copy_to(g)
        st[].ctx.synchronize()
        return 0
    except:
        return 1


@export
def es8gpu_free(handle: Int) abi("C"):
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    st.unsafe_deinit_pointee()
    st.unsafe_free()
