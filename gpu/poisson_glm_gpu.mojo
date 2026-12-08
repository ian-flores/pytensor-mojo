# Poisson regression (log link) logp + gradient with the data on the GPU: one evaluation is
# spread over the GPU, each thread summing a chunk of rows. Per call the host sends the K + 1
# coefficients and reads back one partial sum per thread, which it adds up in float64.
#   handle = pglm_init(n, X, y)      X: n x K row-major, y: n counts (device precision)
#   pglm_eval(handle, beta, grad, logp)   beta, grad: K + 1 float64 (intercept first); logp: 1
#   pglm_free(handle)
# Model: a ~ Normal(0, 2), b ~ Normal(0, 1), y ~ Poisson(exp(a + X b)).
# float32 here; data_parallel_check.py derives the float64 variant (NVIDIA only).
from max.gpu import thread_idx, block_idx, block_dim
from max.gpu.host import DeviceContext, DeviceBuffer
from std.math import exp, log, lgamma
from std.memory.alloc import unsafe_alloc

comptime K = 5
comptime P = K + 2          # per-thread partials: logp, d/da, d/db_1..K
comptime CHUNK = 256        # rows per GPU thread: fewer, larger chunks mean less to copy back
comptime BLOCK = 256
comptime HALF_LOG_2PI = 0.91893853320467274178


def kernel(
    xb: Pointer[Float32, MutAnyOrigin],
    yb: Pointer[Float32, MutAnyOrigin],
    bb: Pointer[Float32, MutAnyOrigin],
    res: Pointer[Float32, MutAnyOrigin],
    n: Int32,
    n_threads: Int32,
):
    var t = Int(block_idx.x * block_dim.x + thread_idx.x)
    if t >= Int(n_threads):
        return
    var a = bb[unsafe_offset=0]
    var b = SIMD[DType.float32, 8](0)
    comptime for k in range(K):
        b[k] = bb[unsafe_offset=1 + k]
    var lp = Float32(0)
    var ga = Float32(0)
    var gb = SIMD[DType.float32, 8](0)
    var r0 = t * CHUNK
    var r1 = min(r0 + CHUNK, Int(n))
    for r in range(r0, r1):
        var x = SIMD[DType.float32, 8](0)
        comptime for k in range(K):
            x[k] = xb[unsafe_offset=r * K + k]
        var eta = a + (x * b).reduce_add()
        var mu = exp(eta)
        var y = yb[unsafe_offset=r]
        lp += y * eta - mu
        var d = y - mu
        ga += d
        gb = gb + x * d
    res[unsafe_offset=t * P] = lp
    res[unsafe_offset=t * P + 1] = ga
    comptime for k in range(K):
        res[unsafe_offset=t * P + 2 + k] = gb[k]


struct State(Movable):
    var ctx: DeviceContext
    var xb: DeviceBuffer[DType.float32]
    var yb: DeviceBuffer[DType.float32]
    var bb: DeviceBuffer[DType.float32]
    var ob: DeviceBuffer[DType.float32]
    var beta: Pointer[Float32, MutUntrackedOrigin]
    var part: Pointer[Float32, MutUntrackedOrigin]
    var n: Int
    var n_threads: Int
    var const_term: Float64

    def __init__(out self, n: Int, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]) raises:
        self.n = n
        self.n_threads = (n + CHUNK - 1) // CHUNK
        self.ctx = DeviceContext()
        self.xb = self.ctx.enqueue_create_buffer[DType.float32](n * K)
        self.yb = self.ctx.enqueue_create_buffer[DType.float32](n)
        self.bb = self.ctx.enqueue_create_buffer[DType.float32](K + 1)
        self.ob = self.ctx.enqueue_create_buffer[DType.float32](self.n_threads * P)
        self.beta = unsafe_alloc[Float32](K + 1)
        self.part = unsafe_alloc[Float32](self.n_threads * P)
        self.xb.enqueue_copy_from(x)
        self.yb.enqueue_copy_from(y)
        self.ctx.synchronize()
        # -sum(lgamma(y + 1)) does not depend on the parameters: once, on the host
        var c = Float64(0)
        for i in range(n):
            c -= lgamma(Float64(y[unsafe_offset=i]) + 1.0)
        self.const_term = c


@export
def pglm_init(n: Int32, x: Pointer[Float32, MutAnyOrigin], y: Pointer[Float32, MutAnyOrigin]) abi("C") -> Int:
    try:
        var p = unsafe_alloc[State](1)
        p.unsafe_write(State(Int(n), x, y))
        return Int(p)
    except:
        return 0


@export
def pglm_eval(
    handle: Int,
    beta: Pointer[Float64, MutAnyOrigin],
    grad: Pointer[Float64, MutAnyOrigin],
    logp: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    var nt = st[].n_threads
    try:
        for k in range(K + 1):
            st[].beta[unsafe_offset=k] = Float32(beta[unsafe_offset=k])
        st[].bb.enqueue_copy_from(st[].beta)
        st[].ctx.enqueue_function[kernel](
            st[].xb.unsafe_ptr(), st[].yb.unsafe_ptr(), st[].bb.unsafe_ptr(), st[].ob.unsafe_ptr(),
            Int32(st[].n), Int32(nt), grid_dim=(nt + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        st[].ob.enqueue_copy_to(st[].part)
        st[].ctx.synchronize()
    except:
        return 1
    # add the per-thread partial sums in float64, then the priors
    var lp = st[].const_term
    for k in range(K + 1):
        grad[unsafe_offset=k] = 0.0
    for t in range(nt):
        lp += Float64(st[].part[unsafe_offset=t * P])
        for k in range(K + 1):
            grad[unsafe_offset=k] += Float64(st[].part[unsafe_offset=t * P + 1 + k])
    var a = beta[unsafe_offset=0]
    lp += -0.5 * (a / 2.0) * (a / 2.0) - log(2.0) - HALF_LOG_2PI
    grad[unsafe_offset=0] -= a / 4.0
    for k in range(1, K + 1):
        var bk = beta[unsafe_offset=k]
        lp += -0.5 * bk * bk - HALF_LOG_2PI
        grad[unsafe_offset=k] -= bk
    logp[unsafe_offset=0] = lp
    return 0 if lp == lp else 1


@export
def pglm_free(handle: Int) abi("C"):
    var st = Pointer[State, MutAnyOrigin](unsafe_from_address=handle)
    st[].beta.unsafe_free()
    st[].part.unsafe_free()
    st.unsafe_deinit_pointee()
    st.unsafe_free()


# ---- the sampler ABI (sampler/src/lib.rs): mojo-nuts can sample this library directly.
#   pglm_dim(data), pglm_gpu_init(data) -> handle, pglm_logp_grad(handle, x, grad, logp),
#   pglm_gpu_free(handle). data: float64 [n, X (n x K, row-major), y (n)].
@export
def pglm_dim(data: Pointer[Float64, MutAnyOrigin]) abi("C") -> Int32:
    return Int32(K + 1)


@export
def pglm_gpu_init(data: Pointer[Float64, MutAnyOrigin]) abi("C") -> Int:
    var n = Int(data[unsafe_offset=0])
    var x = unsafe_alloc[Float32](n * K)
    var y = unsafe_alloc[Float32](n)
    for i in range(n * K):
        x[unsafe_offset=i] = Float32(data[unsafe_offset=1 + i])
    for i in range(n):
        y[unsafe_offset=i] = Float32(data[unsafe_offset=1 + n * K + i])
    var handle = pglm_init(
        Int32(n),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(x)),
        Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(y)),
    )
    x.unsafe_free()
    y.unsafe_free()
    return handle


@export
def pglm_logp_grad(
    handle: Pointer[Float64, MutAnyOrigin],
    x: Pointer[Float64, MutAnyOrigin],
    grad: Pointer[Float64, MutAnyOrigin],
    logp: Pointer[Float64, MutAnyOrigin],
) abi("C") -> Int32:
    return pglm_eval(Int(handle), x, grad, logp)


@export
def pglm_gpu_free(handle: Int) abi("C"):
    pglm_free(handle)
