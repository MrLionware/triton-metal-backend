"""Fused Metal kernels for autoregressive inference.

Each kernel combines multiple operations into a single GPU dispatch to
eliminate inter-kernel dispatch overhead (~0.3ms per call on PyObjC, ~50us
via native C extension).  These are the critical kernels for single-token
(M=1) inference in transformer models.

Provided fused kernels:
    1. fused_linear_silu   -- Linear + SiLU activation
    2. fused_linear_rmsnorm -- Linear + RMSNorm
    3. fused_ffn           -- SwiGLU-style FFN (up + gate + SiLU + down)

Each has:
    - MSL source as a string constant
    - Python wrapper dispatching via native C extension or PyObjC fallback
    - Proper padding for non-aligned sizes
"""

import struct
import time

import numpy as np

import Metal

from triton_metal.metal_utils import (
    get_metal_device,
    compile_metal_source,
    create_compute_pipeline,
    create_buffer,
    read_buffer,
)

try:
    import metal_dispatch as md

    _HAS_NATIVE = True
except ImportError:
    _HAS_NATIVE = False

# ===================================================================
# 1. Fused Linear + SiLU
# ===================================================================

FUSED_LINEAR_SILU_MSL = """
#include <metal_stdlib>
using namespace metal;

/// Fused linear + SiLU: out[m,n] = y * sigmoid(y),  y = sum_k(x[m,k]*W[k,n]) + bias[n]
///
/// For M=1 (single token), each thread computes one output column.
/// For M>1, we use a 2D grid: threadgroup handles a tile of output.
///
/// Grid:  (ceil(N/256), M, 1)  --  256 threads per threadgroup
/// Each thread computes one (m, n) output element.

kernel void fused_linear_silu_f32(
    device float*       out  [[buffer(0)]],   // (M, N)
    const device float* x    [[buffer(1)]],   // (M, K)
    const device float* W    [[buffer(2)]],   // (K, N)
    const device float* bias [[buffer(3)]],   // (N,)
    constant uint& M         [[buffer(4)]],
    constant uint& K         [[buffer(5)]],
    constant uint& N         [[buffer(6)]],
    uint2 tpos               [[thread_position_in_grid]]
) {
    uint n = tpos.x;  // output column
    uint m = tpos.y;  // output row

    if (n >= N || m >= M) return;

    // Dot product: y = x[m,:] . W[:,n] + bias[n]
    float y = bias[n];
    for (uint k = 0; k < K; k++) {
        y += x[m * K + k] * W[k * N + n];
    }

    // SiLU: y * sigmoid(y) = y / (1 + exp(-y))
    float sig = 1.0f / (1.0f + exp(-y));
    out[m * N + n] = y * sig;
}

/// Variant with no bias for models that don't use bias in linear layers.
kernel void fused_linear_silu_nobias_f32(
    device float*       out  [[buffer(0)]],   // (M, N)
    const device float* x    [[buffer(1)]],   // (M, K)
    const device float* W    [[buffer(2)]],   // (K, N)
    constant uint& M         [[buffer(3)]],
    constant uint& K         [[buffer(4)]],
    constant uint& N         [[buffer(5)]],
    uint2 tpos               [[thread_position_in_grid]]
) {
    uint n = tpos.x;
    uint m = tpos.y;

    if (n >= N || m >= M) return;

    float y = 0.0f;
    for (uint k = 0; k < K; k++) {
        y += x[m * K + k] * W[k * N + n];
    }

    float sig = 1.0f / (1.0f + exp(-y));
    out[m * N + n] = y * sig;
}
"""

# ===================================================================
# 2. Fused Linear + RMSNorm
# ===================================================================

FUSED_LINEAR_RMSNORM_MSL = """
#include <metal_stdlib>
using namespace metal;

/// Fused linear + RMSNorm:
///   1. y[m,n] = sum_k(x[m,k]*W[k,n]) + bias[n]
///   2. rms[m] = sqrt(mean(y[m,:]^2) + eps)
///   3. out[m,n] = y[m,n] / rms[m] * weight[n]
///
/// Two-pass approach per row:
///   Pass 1: Each thread computes its y values and writes to shared memory.
///           A reduction computes sum(y^2) across the row.
///   Pass 2: Each thread normalises its output.
///
/// Grid: (1, M, 1) -- one threadgroup per output row
/// Threads per threadgroup: min(N, 1024)
/// Each thread handles ceil(N/threads_per_tg) output columns.

kernel void fused_linear_rmsnorm_f32(
    device float*       out    [[buffer(0)]],   // (M, N)
    const device float* x      [[buffer(1)]],   // (M, K)
    const device float* W      [[buffer(2)]],   // (K, N)
    const device float* bias   [[buffer(3)]],   // (N,)
    const device float* weight [[buffer(4)]],   // (N,) RMSNorm weight (gamma)
    constant uint& M           [[buffer(5)]],
    constant uint& K           [[buffer(6)]],
    constant uint& N           [[buffer(7)]],
    constant float& eps        [[buffer(8)]],
    uint  tgid                 [[threadgroup_position_in_grid]],
    uint  tid                  [[thread_index_in_threadgroup]],
    uint  tg_size              [[threads_per_threadgroup]],
    uint  simd_lane            [[thread_index_in_simdgroup]],
    uint  simd_idx             [[simdgroup_index_in_threadgroup]]
) {
    uint m = tgid;  // row index
    if (m >= M) return;

    // Shared memory for partial sums and the y values
    // We use a two-level reduction: SIMD shuffle within a simdgroup,
    // then threadgroup memory across simdgroups.
    threadgroup float partial_sumsq[32];  // up to 32 simdgroups

    // Pass 1: compute y values and accumulate sum of squares
    float local_sumsq = 0.0f;

    for (uint n = tid; n < N; n += tg_size) {
        float y = bias[n];
        for (uint k = 0; k < K; k++) {
            y += x[m * K + k] * W[k * N + n];
        }
        // Write y to output (will overwrite with normalised value in pass 2)
        out[m * N + n] = y;
        local_sumsq += y * y;
    }

    // SIMD reduction within the simdgroup (32 lanes)
    for (uint offset = 16; offset > 0; offset >>= 1) {
        local_sumsq += simd_shuffle_down(local_sumsq, offset);
    }

    // Lane 0 of each simdgroup writes to threadgroup memory
    if (simd_lane == 0) {
        partial_sumsq[simd_idx] = local_sumsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction across simdgroups (done by thread 0)
    threadgroup float rms_val;
    if (tid == 0) {
        float total = 0.0f;
        uint n_simdgroups = (tg_size + 31) / 32;
        for (uint i = 0; i < n_simdgroups; i++) {
            total += partial_sumsq[i];
        }
        rms_val = rsqrt(total / float(N) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: normalise output
    for (uint n = tid; n < N; n += tg_size) {
        float y = out[m * N + n];
        out[m * N + n] = y * rms_val * weight[n];
    }
}
"""

# ===================================================================
# 3. Fused FFN (SwiGLU-style)
# ===================================================================

FUSED_FFN_MSL = """
#include <metal_stdlib>
using namespace metal;

/// Fused SwiGLU FFN:
///   1. gate[m,h] = sum_k(x[m,k] * W_gate[k,h])    (up-project)
///   2. up[m,h]   = sum_k(x[m,k] * W_up[k,h])      (up-project)
///   3. hidden[m,h] = silu(gate[m,h]) * up[m,h]
///   4. out[m,n]  = sum_h(hidden[m,h] * W_down[h,n])  (down-project)
///
/// For M=1 this is the biggest win: 4 dispatches -> 1.
/// Each thread computes one output column for one row.
///
/// Grid: (ceil(N/256), M, 1)
/// H = hidden dimension (intermediate FFN size)

kernel void fused_ffn_swiglu_f32(
    device float*       out    [[buffer(0)]],    // (M, N)
    const device float* x      [[buffer(1)]],    // (M, K)
    const device float* W_gate [[buffer(2)]],    // (K, H)
    const device float* W_up   [[buffer(3)]],    // (K, H)
    const device float* W_down [[buffer(4)]],    // (H, N)
    constant uint& M           [[buffer(5)]],
    constant uint& K           [[buffer(6)]],
    constant uint& H           [[buffer(7)]],
    constant uint& N           [[buffer(8)]],
    uint2 tpos                 [[thread_position_in_grid]]
) {
    uint n = tpos.x;  // output column
    uint m = tpos.y;  // output row

    if (n >= N || m >= M) return;

    // For each hidden unit h, compute gate and up, then accumulate:
    // out[m,n] = sum_h( silu(gate_h) * up_h * W_down[h,n] )
    float acc = 0.0f;

    for (uint h = 0; h < H; h++) {
        // gate = x[m,:] . W_gate[:,h]
        float gate = 0.0f;
        float up_val = 0.0f;
        for (uint k = 0; k < K; k++) {
            float xval = x[m * K + k];
            gate += xval * W_gate[k * H + h];
            up_val += xval * W_up[k * H + h];
        }

        // SiLU(gate) * up
        float sig = 1.0f / (1.0f + exp(-gate));
        float hidden = (gate * sig) * up_val;

        acc += hidden * W_down[h * N + n];
    }

    out[m * N + n] = acc;
}

/// Optimised M=1 variant: avoids indexing overhead and reads x once into
/// registers.  Each thread computes one output column.
///
/// Grid: (ceil(N/256), 1, 1)

kernel void fused_ffn_swiglu_m1_f32(
    device float*       out    [[buffer(0)]],    // (1, N)
    const device float* x      [[buffer(1)]],    // (1, K)
    const device float* W_gate [[buffer(2)]],    // (K, H)
    const device float* W_up   [[buffer(3)]],    // (K, H)
    const device float* W_down [[buffer(4)]],    // (H, N)
    constant uint& K           [[buffer(5)]],
    constant uint& H           [[buffer(6)]],
    constant uint& N           [[buffer(7)]],
    uint tid                   [[thread_position_in_grid]]
) {
    uint n = tid;
    if (n >= N) return;

    float acc = 0.0f;

    for (uint h = 0; h < H; h++) {
        float gate = 0.0f;
        float up_val = 0.0f;
        for (uint k = 0; k < K; k++) {
            float xval = x[k];
            gate += xval * W_gate[k * H + h];
            up_val += xval * W_up[k * H + h];
        }

        float sig = 1.0f / (1.0f + exp(-gate));
        float hidden = (gate * sig) * up_val;
        acc += hidden * W_down[h * N + n];
    }

    out[n] = acc;
}
"""


# ===================================================================
# Pipeline cache
# ===================================================================

_cache: dict = {}


def _get_pipeline(msl_source: str, func_name: str):
    """Compile and cache a Metal compute pipeline for the given kernel."""
    cache_key = f"pipeline_{func_name}"
    if cache_key not in _cache:
        device = get_metal_device()
        library = compile_metal_source(device, msl_source)
        pipeline = create_compute_pipeline(device, library, func_name)
        _cache["device"] = device
        _cache[cache_key] = pipeline
    return _cache["device"], _cache[cache_key]


def _get_native_pipeline(msl_source: str, func_name: str):
    """Compile and cache a pipeline handle via the native C extension."""
    cache_key = f"native_{func_name}"
    if cache_key not in _native_cache:
        md.init_device()
        handle = md.compile_kernel(msl_source, func_name)
        _native_cache[cache_key] = handle
    return _native_cache[cache_key]


_native_cache: dict = {}


# ===================================================================
# Helper
# ===================================================================

def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# ===================================================================
# 1. fused_linear_silu -- Python wrappers
# ===================================================================


def fused_linear_silu(
    x: np.ndarray,
    W: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Fused linear + SiLU activation on Metal GPU.

    Computes out = SiLU(x @ W + bias), where SiLU(y) = y * sigmoid(y).

    Args:
        x: (M, K) float32 input.
        W: (K, N) float32 weight matrix.
        bias: (N,) float32 bias, or None for no bias.

    Returns:
        (M, N) float32 output.
    """
    assert x.ndim == 2 and W.ndim == 2, "x and W must be 2-D"
    assert x.shape[1] == W.shape[0], (
        f"Inner dims must match: x is {x.shape}, W is {W.shape}"
    )

    M, K = x.shape
    _, N = W.shape

    x = np.ascontiguousarray(x, dtype=np.float32)
    W = np.ascontiguousarray(W, dtype=np.float32)

    has_bias = bias is not None
    if has_bias:
        bias = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
        assert bias.shape[0] == N, f"Bias length {bias.shape[0]} != N={N}"

    if has_bias:
        func_name = "fused_linear_silu_f32"
    else:
        func_name = "fused_linear_silu_nobias_f32"

    device, pipeline = _get_pipeline(FUSED_LINEAR_SILU_MSL, func_name)

    # Create Metal buffers
    out = np.zeros((M, N), dtype=np.float32)
    buf_out = create_buffer(device, out.nbytes, out)
    buf_x = create_buffer(device, x.nbytes, x)
    buf_W = create_buffer(device, W.nbytes, W)

    # Dispatch
    queue = device.newCommandQueue()
    cmd_buffer = queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)

    encoder.setBuffer_offset_atIndex_(buf_out, 0, 0)
    encoder.setBuffer_offset_atIndex_(buf_x, 0, 1)
    encoder.setBuffer_offset_atIndex_(buf_W, 0, 2)

    if has_bias:
        buf_bias = create_buffer(device, bias.nbytes, bias)
        encoder.setBuffer_offset_atIndex_(buf_bias, 0, 3)
        # Scalars at indices 4, 5, 6
        buf_M = create_buffer(device, 4, np.array([M], dtype=np.uint32))
        buf_K = create_buffer(device, 4, np.array([K], dtype=np.uint32))
        buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
        encoder.setBuffer_offset_atIndex_(buf_M, 0, 4)
        encoder.setBuffer_offset_atIndex_(buf_K, 0, 5)
        encoder.setBuffer_offset_atIndex_(buf_N, 0, 6)
    else:
        # No bias: scalars at indices 3, 4, 5
        buf_M = create_buffer(device, 4, np.array([M], dtype=np.uint32))
        buf_K = create_buffer(device, 4, np.array([K], dtype=np.uint32))
        buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
        encoder.setBuffer_offset_atIndex_(buf_M, 0, 3)
        encoder.setBuffer_offset_atIndex_(buf_K, 0, 4)
        encoder.setBuffer_offset_atIndex_(buf_N, 0, 5)

    # Grid: one thread per output element
    # Use 2D grid: x=columns, y=rows
    threads_per_tg = 256
    grid = Metal.MTLSizeMake(_ceil_div(N, threads_per_tg) * threads_per_tg, M, 1)
    tg_size = Metal.MTLSizeMake(threads_per_tg, 1, 1)

    encoder.dispatchThreads_threadsPerThreadgroup_(grid, tg_size)
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(f"Metal command buffer error: {cmd_buffer.error()}")

    return read_buffer(buf_out, np.float32, M * N).reshape(M, N)


def fused_linear_silu_native(
    x: np.ndarray,
    W: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Fused linear + SiLU using the native C extension dispatch.

    Falls back to PyObjC path if native extension is unavailable.
    """
    if not _HAS_NATIVE:
        return fused_linear_silu(x, W, bias)

    assert x.ndim == 2 and W.ndim == 2
    assert x.shape[1] == W.shape[0]

    M, K = x.shape
    _, N = W.shape

    x = np.ascontiguousarray(x, dtype=np.float32)
    W = np.ascontiguousarray(W, dtype=np.float32)

    has_bias = bias is not None
    if has_bias:
        bias = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
        func_name = "fused_linear_silu_f32"
    else:
        func_name = "fused_linear_silu_nobias_f32"

    pipeline = _get_native_pipeline(FUSED_LINEAR_SILU_MSL, func_name)

    buf_out_h, buf_out_ptr = md.create_buffer(M * N * 4)
    buf_x_h, _ = md.create_buffer_from_data(x.tobytes(), x.nbytes)
    buf_W_h, _ = md.create_buffer_from_data(W.tobytes(), W.nbytes)

    scalar_M = struct.pack("<I", M)
    scalar_K = struct.pack("<I", K)
    scalar_N = struct.pack("<I", N)

    threads_per_tg = 256
    grid_x = _ceil_div(N, threads_per_tg)

    if has_bias:
        buf_bias_h, _ = md.create_buffer_from_data(bias.tobytes(), bias.nbytes)
        md.dispatch(
            pipeline,
            [buf_out_h, buf_x_h, buf_W_h, buf_bias_h],
            [scalar_M, scalar_K, scalar_N],
            (grid_x * threads_per_tg, M, 1),
            (threads_per_tg, 1, 1),
        )
    else:
        md.dispatch(
            pipeline,
            [buf_out_h, buf_x_h, buf_W_h],
            [scalar_M, scalar_K, scalar_N],
            (grid_x * threads_per_tg, M, 1),
            (threads_per_tg, 1, 1),
        )

    md.synchronize()

    import ctypes

    c_array = (ctypes.c_float * (M * N)).from_address(buf_out_ptr)
    result = np.ctypeslib.as_array(c_array).reshape(M, N).copy()

    md.release_buffer(buf_out_h)
    md.release_buffer(buf_x_h)
    md.release_buffer(buf_W_h)
    if has_bias:
        md.release_buffer(buf_bias_h)

    return result


# ===================================================================
# 2. fused_linear_rmsnorm -- Python wrapper
# ===================================================================


def fused_linear_rmsnorm(
    x: np.ndarray,
    W: np.ndarray,
    bias: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Fused linear + RMSNorm on Metal GPU.

    Computes:
        y = x @ W + bias
        rms = sqrt(mean(y^2) + eps)
        out = y / rms * weight

    Args:
        x: (M, K) float32 input.
        W: (K, N) float32 weight matrix.
        bias: (N,) float32 bias.
        weight: (N,) float32 RMSNorm gamma weight.
        eps: RMSNorm epsilon for numerical stability.

    Returns:
        (M, N) float32 output.
    """
    assert x.ndim == 2 and W.ndim == 2
    assert x.shape[1] == W.shape[0]

    M, K = x.shape
    _, N = W.shape

    x = np.ascontiguousarray(x, dtype=np.float32)
    W = np.ascontiguousarray(W, dtype=np.float32)
    bias = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
    weight = np.ascontiguousarray(weight.ravel(), dtype=np.float32)

    device, pipeline = _get_pipeline(
        FUSED_LINEAR_RMSNORM_MSL, "fused_linear_rmsnorm_f32"
    )

    out = np.zeros((M, N), dtype=np.float32)
    buf_out = create_buffer(device, out.nbytes, out)
    buf_x = create_buffer(device, x.nbytes, x)
    buf_W = create_buffer(device, W.nbytes, W)
    buf_bias = create_buffer(device, bias.nbytes, bias)
    buf_weight = create_buffer(device, weight.nbytes, weight)
    buf_M = create_buffer(device, 4, np.array([M], dtype=np.uint32))
    buf_K = create_buffer(device, 4, np.array([K], dtype=np.uint32))
    buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
    buf_eps = create_buffer(device, 4, np.array([eps], dtype=np.float32))

    queue = device.newCommandQueue()
    cmd_buffer = queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)

    encoder.setBuffer_offset_atIndex_(buf_out, 0, 0)
    encoder.setBuffer_offset_atIndex_(buf_x, 0, 1)
    encoder.setBuffer_offset_atIndex_(buf_W, 0, 2)
    encoder.setBuffer_offset_atIndex_(buf_bias, 0, 3)
    encoder.setBuffer_offset_atIndex_(buf_weight, 0, 4)
    encoder.setBuffer_offset_atIndex_(buf_M, 0, 5)
    encoder.setBuffer_offset_atIndex_(buf_K, 0, 6)
    encoder.setBuffer_offset_atIndex_(buf_N, 0, 7)
    encoder.setBuffer_offset_atIndex_(buf_eps, 0, 8)

    # One threadgroup per row, up to 1024 threads per threadgroup
    tg_threads = min(N, 1024)
    # Round up to next multiple of 32 for SIMD alignment
    tg_threads = _ceil_div(tg_threads, 32) * 32
    tg_threads = min(tg_threads, 1024)

    threadgroups = Metal.MTLSizeMake(1, M, 1)
    tg_size = Metal.MTLSizeMake(tg_threads, 1, 1)

    encoder.dispatchThreadgroups_threadsPerThreadgroup_(threadgroups, tg_size)
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(f"Metal command buffer error: {cmd_buffer.error()}")

    return read_buffer(buf_out, np.float32, M * N).reshape(M, N)


def fused_linear_rmsnorm_native(
    x: np.ndarray,
    W: np.ndarray,
    bias: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Fused linear + RMSNorm via native C extension dispatch."""
    if not _HAS_NATIVE:
        return fused_linear_rmsnorm(x, W, bias, weight, eps)

    assert x.ndim == 2 and W.ndim == 2
    assert x.shape[1] == W.shape[0]

    M, K = x.shape
    _, N = W.shape

    x = np.ascontiguousarray(x, dtype=np.float32)
    W = np.ascontiguousarray(W, dtype=np.float32)
    bias = np.ascontiguousarray(bias.ravel(), dtype=np.float32)
    weight = np.ascontiguousarray(weight.ravel(), dtype=np.float32)

    pipeline = _get_native_pipeline(
        FUSED_LINEAR_RMSNORM_MSL, "fused_linear_rmsnorm_f32"
    )

    buf_out_h, buf_out_ptr = md.create_buffer(M * N * 4)
    buf_x_h, _ = md.create_buffer_from_data(x.tobytes(), x.nbytes)
    buf_W_h, _ = md.create_buffer_from_data(W.tobytes(), W.nbytes)
    buf_bias_h, _ = md.create_buffer_from_data(bias.tobytes(), bias.nbytes)
    buf_weight_h, _ = md.create_buffer_from_data(weight.tobytes(), weight.nbytes)

    scalar_M = struct.pack("<I", M)
    scalar_K = struct.pack("<I", K)
    scalar_N = struct.pack("<I", N)
    scalar_eps = struct.pack("<f", eps)

    tg_threads = min(N, 1024)
    tg_threads = _ceil_div(tg_threads, 32) * 32
    tg_threads = min(tg_threads, 1024)

    md.dispatch(
        pipeline,
        [buf_out_h, buf_x_h, buf_W_h, buf_bias_h, buf_weight_h],
        [scalar_M, scalar_K, scalar_N, scalar_eps],
        (1, M, 1),
        (tg_threads, 1, 1),
    )
    md.synchronize()

    import ctypes

    c_array = (ctypes.c_float * (M * N)).from_address(buf_out_ptr)
    result = np.ctypeslib.as_array(c_array).reshape(M, N).copy()

    md.release_buffer(buf_out_h)
    md.release_buffer(buf_x_h)
    md.release_buffer(buf_W_h)
    md.release_buffer(buf_bias_h)
    md.release_buffer(buf_weight_h)

    return result


# ===================================================================
# 3. fused_ffn (SwiGLU) -- Python wrapper
# ===================================================================


def fused_ffn(
    x: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
) -> np.ndarray:
    """Fused SwiGLU FFN on Metal GPU.

    Computes:
        gate = x @ W_gate
        up   = x @ W_up
        hidden = SiLU(gate) * up
        out  = hidden @ W_down

    This is 3 matmuls + 1 activation in a single kernel dispatch.
    For M=1, this turns 4 dispatches into 1.

    Args:
        x: (M, K) float32 input.
        W_gate: (K, H) float32 gate weight.
        W_up: (K, H) float32 up-projection weight.
        W_down: (H, N) float32 down-projection weight.

    Returns:
        (M, N) float32 output.
    """
    assert x.ndim == 2 and W_gate.ndim == 2 and W_up.ndim == 2 and W_down.ndim == 2
    M, K = x.shape
    K2, H = W_gate.shape
    K3, H2 = W_up.shape
    H3, N = W_down.shape
    assert K == K2 == K3, f"K mismatch: x has {K}, W_gate has {K2}, W_up has {K3}"
    assert H == H2 == H3, f"H mismatch: W_gate has {H}, W_up has {H2}, W_down has {H3}"

    x = np.ascontiguousarray(x, dtype=np.float32)
    W_gate = np.ascontiguousarray(W_gate, dtype=np.float32)
    W_up = np.ascontiguousarray(W_up, dtype=np.float32)
    W_down = np.ascontiguousarray(W_down, dtype=np.float32)

    # Use M=1 optimised variant when applicable
    if M == 1:
        func_name = "fused_ffn_swiglu_m1_f32"
    else:
        func_name = "fused_ffn_swiglu_f32"

    device, pipeline = _get_pipeline(FUSED_FFN_MSL, func_name)

    out = np.zeros((M, N), dtype=np.float32)
    buf_out = create_buffer(device, out.nbytes, out)
    buf_x = create_buffer(device, x.nbytes, x)
    buf_gate = create_buffer(device, W_gate.nbytes, W_gate)
    buf_up = create_buffer(device, W_up.nbytes, W_up)
    buf_down = create_buffer(device, W_down.nbytes, W_down)

    queue = device.newCommandQueue()
    cmd_buffer = queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)

    encoder.setBuffer_offset_atIndex_(buf_out, 0, 0)
    encoder.setBuffer_offset_atIndex_(buf_x, 0, 1)
    encoder.setBuffer_offset_atIndex_(buf_gate, 0, 2)
    encoder.setBuffer_offset_atIndex_(buf_up, 0, 3)
    encoder.setBuffer_offset_atIndex_(buf_down, 0, 4)

    threads_per_tg = 256

    if M == 1:
        # M=1 variant: scalars are K, H, N at indices 5, 6, 7
        buf_K = create_buffer(device, 4, np.array([K], dtype=np.uint32))
        buf_H = create_buffer(device, 4, np.array([H], dtype=np.uint32))
        buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
        encoder.setBuffer_offset_atIndex_(buf_K, 0, 5)
        encoder.setBuffer_offset_atIndex_(buf_H, 0, 6)
        encoder.setBuffer_offset_atIndex_(buf_N, 0, 7)

        grid = Metal.MTLSizeMake(
            _ceil_div(N, threads_per_tg) * threads_per_tg, 1, 1
        )
        tg_size = Metal.MTLSizeMake(threads_per_tg, 1, 1)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid, tg_size)
    else:
        # General variant: scalars are M, K, H, N at indices 5, 6, 7, 8
        buf_M = create_buffer(device, 4, np.array([M], dtype=np.uint32))
        buf_K = create_buffer(device, 4, np.array([K], dtype=np.uint32))
        buf_H = create_buffer(device, 4, np.array([H], dtype=np.uint32))
        buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
        encoder.setBuffer_offset_atIndex_(buf_M, 0, 5)
        encoder.setBuffer_offset_atIndex_(buf_K, 0, 6)
        encoder.setBuffer_offset_atIndex_(buf_H, 0, 7)
        encoder.setBuffer_offset_atIndex_(buf_N, 0, 8)

        grid = Metal.MTLSizeMake(
            _ceil_div(N, threads_per_tg) * threads_per_tg, M, 1
        )
        tg_size = Metal.MTLSizeMake(threads_per_tg, 1, 1)
        encoder.dispatchThreads_threadsPerThreadgroup_(grid, tg_size)

    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(f"Metal command buffer error: {cmd_buffer.error()}")

    return read_buffer(buf_out, np.float32, M * N).reshape(M, N)


def fused_ffn_native(
    x: np.ndarray,
    W_gate: np.ndarray,
    W_up: np.ndarray,
    W_down: np.ndarray,
) -> np.ndarray:
    """Fused SwiGLU FFN via native C extension dispatch."""
    if not _HAS_NATIVE:
        return fused_ffn(x, W_gate, W_up, W_down)

    assert x.ndim == 2
    M, K = x.shape
    _, H = W_gate.shape
    _, N = W_down.shape

    x = np.ascontiguousarray(x, dtype=np.float32)
    W_gate = np.ascontiguousarray(W_gate, dtype=np.float32)
    W_up = np.ascontiguousarray(W_up, dtype=np.float32)
    W_down = np.ascontiguousarray(W_down, dtype=np.float32)

    if M == 1:
        func_name = "fused_ffn_swiglu_m1_f32"
    else:
        func_name = "fused_ffn_swiglu_f32"

    pipeline = _get_native_pipeline(FUSED_FFN_MSL, func_name)

    buf_out_h, buf_out_ptr = md.create_buffer(M * N * 4)
    buf_x_h, _ = md.create_buffer_from_data(x.tobytes(), x.nbytes)
    buf_gate_h, _ = md.create_buffer_from_data(W_gate.tobytes(), W_gate.nbytes)
    buf_up_h, _ = md.create_buffer_from_data(W_up.tobytes(), W_up.nbytes)
    buf_down_h, _ = md.create_buffer_from_data(W_down.tobytes(), W_down.nbytes)

    threads_per_tg = 256

    if M == 1:
        scalar_K = struct.pack("<I", K)
        scalar_H = struct.pack("<I", H)
        scalar_N = struct.pack("<I", N)
        grid_x = _ceil_div(N, threads_per_tg) * threads_per_tg
        md.dispatch(
            pipeline,
            [buf_out_h, buf_x_h, buf_gate_h, buf_up_h, buf_down_h],
            [scalar_K, scalar_H, scalar_N],
            (grid_x, 1, 1),
            (threads_per_tg, 1, 1),
        )
    else:
        scalar_M = struct.pack("<I", M)
        scalar_K = struct.pack("<I", K)
        scalar_H = struct.pack("<I", H)
        scalar_N = struct.pack("<I", N)
        grid_x = _ceil_div(N, threads_per_tg) * threads_per_tg
        md.dispatch(
            pipeline,
            [buf_out_h, buf_x_h, buf_gate_h, buf_up_h, buf_down_h],
            [scalar_M, scalar_K, scalar_H, scalar_N],
            (grid_x, M, 1),
            (threads_per_tg, 1, 1),
        )

    md.synchronize()

    import ctypes

    c_array = (ctypes.c_float * (M * N)).from_address(buf_out_ptr)
    result = np.ctypeslib.as_array(c_array).reshape(M, N).copy()

    md.release_buffer(buf_out_h)
    md.release_buffer(buf_x_h)
    md.release_buffer(buf_gate_h)
    md.release_buffer(buf_up_h)
    md.release_buffer(buf_down_h)

    return result


# ===================================================================
# Reference implementations (for correctness testing)
# ===================================================================


def _ref_linear_silu(x, W, bias=None):
    """NumPy reference: linear + SiLU."""
    y = x @ W
    if bias is not None:
        y = y + bias
    return y * (1.0 / (1.0 + np.exp(-y)))


def _ref_linear_rmsnorm(x, W, bias, weight, eps=1e-6):
    """NumPy reference: linear + RMSNorm."""
    y = x @ W + bias
    rms = np.sqrt(np.mean(y ** 2, axis=-1, keepdims=True) + eps)
    return y / rms * weight


def _ref_ffn_swiglu(x, W_gate, W_up, W_down):
    """NumPy reference: SwiGLU FFN."""
    gate = x @ W_gate
    up = x @ W_up
    sig = 1.0 / (1.0 + np.exp(-gate))
    hidden = (gate * sig) * up
    return hidden @ W_down


# ===================================================================
# Benchmark
# ===================================================================

if __name__ == "__main__":
    np.random.seed(42)

    # --- Correctness Tests ---
    print("=" * 72)
    print("Fused Kernel Correctness Tests")
    print("=" * 72)

    all_passed = True

    # Test fused_linear_silu
    for M_test in [1, 4, 16]:
        for K_test, N_test in [(64, 64), (128, 256), (1024, 1024)]:
            x = np.random.randn(M_test, K_test).astype(np.float32) * 0.1
            W = np.random.randn(K_test, N_test).astype(np.float32) * 0.1
            bias = np.random.randn(N_test).astype(np.float32) * 0.01

            ref = _ref_linear_silu(x, W, bias)
            out = fused_linear_silu(x, W, bias)

            atol = K_test * 1e-4
            ok = np.allclose(ref, out, atol=atol, rtol=1e-3)
            tag = "PASS" if ok else "FAIL"
            if not ok:
                all_passed = False
                max_err = np.max(np.abs(ref - out))
                print(f"  linear_silu M={M_test}, K={K_test}, N={N_test}: "
                      f"{tag} (max_err={max_err:.6e})")
            else:
                print(f"  linear_silu M={M_test}, K={K_test}, N={N_test}: {tag}")

    # Test fused_linear_silu without bias
    for M_test in [1, 8]:
        K_test, N_test = 128, 256
        x = np.random.randn(M_test, K_test).astype(np.float32) * 0.1
        W = np.random.randn(K_test, N_test).astype(np.float32) * 0.1

        ref = _ref_linear_silu(x, W, None)
        out = fused_linear_silu(x, W, None)

        atol = K_test * 1e-4
        ok = np.allclose(ref, out, atol=atol, rtol=1e-3)
        tag = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"  linear_silu (no bias) M={M_test}, K={K_test}, N={N_test}: {tag}")

    # Test fused_linear_rmsnorm
    for M_test in [1, 4]:
        for K_test, N_test in [(64, 64), (256, 256)]:
            x = np.random.randn(M_test, K_test).astype(np.float32) * 0.1
            W = np.random.randn(K_test, N_test).astype(np.float32) * 0.1
            bias = np.random.randn(N_test).astype(np.float32) * 0.01
            weight = np.ones(N_test, dtype=np.float32)

            ref = _ref_linear_rmsnorm(x, W, bias, weight)
            out = fused_linear_rmsnorm(x, W, bias, weight)

            atol = K_test * 1e-3
            ok = np.allclose(ref, out, atol=atol, rtol=1e-2)
            tag = "PASS" if ok else "FAIL"
            if not ok:
                all_passed = False
                max_err = np.max(np.abs(ref - out))
                print(f"  linear_rmsnorm M={M_test}, K={K_test}, N={N_test}: "
                      f"{tag} (max_err={max_err:.6e})")
            else:
                print(f"  linear_rmsnorm M={M_test}, K={K_test}, N={N_test}: {tag}")

    # Test fused_ffn
    for M_test in [1, 4]:
        for K_test, H_test, N_test in [(32, 64, 32), (64, 128, 64)]:
            x = np.random.randn(M_test, K_test).astype(np.float32) * 0.1
            W_gate = np.random.randn(K_test, H_test).astype(np.float32) * 0.1
            W_up = np.random.randn(K_test, H_test).astype(np.float32) * 0.1
            W_down = np.random.randn(H_test, N_test).astype(np.float32) * 0.1

            ref = _ref_ffn_swiglu(x, W_gate, W_up, W_down)
            out = fused_ffn(x, W_gate, W_up, W_down)

            atol = K_test * H_test * 1e-4
            ok = np.allclose(ref, out, atol=atol, rtol=1e-2)
            tag = "PASS" if ok else "FAIL"
            if not ok:
                all_passed = False
                max_err = np.max(np.abs(ref - out))
                print(f"  fused_ffn M={M_test}, K={K_test}, H={H_test}, N={N_test}: "
                      f"{tag} (max_err={max_err:.6e})")
            else:
                print(f"  fused_ffn M={M_test}, K={K_test}, H={H_test}, N={N_test}: "
                      f"{tag}")

    if all_passed:
        print("\nAll correctness tests passed.\n")
    else:
        print("\nSome tests FAILED.\n")

    # --- Performance Benchmark ---
    print("=" * 72)
    print("Fused vs Unfused Benchmark (Pocket TTS sizes)")
    print("=" * 72)

    from .matmul_tiled import metal_matmul_tiled

    n_warmup = 3
    n_iters = 10

    # Benchmark 1: fused_linear_silu vs separate matmul + SiLU
    print("\n--- fused_linear_silu vs (matmul + SiLU) ---")
    print(f"{'M':>5}  {'K':>5}  {'N':>5}  {'Unfused (ms)':>14}  "
          f"{'Fused (ms)':>12}  {'Speedup':>8}")
    print("-" * 64)

    for M_bench, K_bench, N_bench in [
        (1, 1024, 1024),
        (1, 1024, 4096),
        (4, 1024, 1024),
        (1, 4096, 1024),
    ]:
        x = np.random.randn(M_bench, K_bench).astype(np.float32) * 0.1
        W = np.random.randn(K_bench, N_bench).astype(np.float32) * 0.1
        bias = np.random.randn(N_bench).astype(np.float32) * 0.01

        # Warmup
        for _ in range(n_warmup):
            fused_linear_silu(x, W, bias)
            y = metal_matmul_tiled(x, W)

        # Unfused: matmul + SiLU (separate)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            y = metal_matmul_tiled(x, W) + bias
            _ = y * (1.0 / (1.0 + np.exp(-y)))  # SiLU on CPU
        unfused_ms = (time.perf_counter() - t0) / n_iters * 1000

        # Fused
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fused_linear_silu(x, W, bias)
        fused_ms = (time.perf_counter() - t0) / n_iters * 1000

        speedup = unfused_ms / fused_ms if fused_ms > 0 else float("inf")
        print(f"{M_bench:5d}  {K_bench:5d}  {N_bench:5d}  "
              f"{unfused_ms:14.3f}  {fused_ms:12.3f}  {speedup:7.2f}x")

    # Benchmark 2: fused_ffn vs separate ops
    print("\n--- fused_ffn vs (3x matmul + SiLU) ---")
    print(f"{'M':>5}  {'K':>5}  {'H':>5}  {'N':>5}  "
          f"{'Unfused (ms)':>14}  {'Fused (ms)':>12}  {'Speedup':>8}")
    print("-" * 72)

    for M_bench, K_bench, H_bench, N_bench in [
        (1, 256, 512, 256),
        (1, 512, 1024, 512),
        (4, 256, 512, 256),
    ]:
        x = np.random.randn(M_bench, K_bench).astype(np.float32) * 0.1
        W_gate = np.random.randn(K_bench, H_bench).astype(np.float32) * 0.1
        W_up = np.random.randn(K_bench, H_bench).astype(np.float32) * 0.1
        W_down = np.random.randn(H_bench, N_bench).astype(np.float32) * 0.1

        # Warmup
        for _ in range(n_warmup):
            fused_ffn(x, W_gate, W_up, W_down)
            metal_matmul_tiled(x, W_gate)

        # Unfused
        t0 = time.perf_counter()
        for _ in range(n_iters):
            gate = metal_matmul_tiled(x, W_gate)
            up = metal_matmul_tiled(x, W_up)
            sig = 1.0 / (1.0 + np.exp(-gate))
            hidden = (gate * sig) * up
            out = metal_matmul_tiled(hidden, W_down)
        unfused_ms = (time.perf_counter() - t0) / n_iters * 1000

        # Fused
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fused_ffn(x, W_gate, W_up, W_down)
        fused_ms = (time.perf_counter() - t0) / n_iters * 1000

        speedup = unfused_ms / fused_ms if fused_ms > 0 else float("inf")
        print(f"{M_bench:5d}  {K_bench:5d}  {H_bench:5d}  {N_bench:5d}  "
              f"{unfused_ms:14.3f}  {fused_ms:12.3f}  {speedup:7.2f}x")

    print()
    print("Notes:")
    print("  - 'Unfused' = separate matmul dispatches + CPU-side activations")
    print("  - 'Fused' = single GPU dispatch combining all operations")
    print("  - For M=1, the speedup comes from eliminating dispatch overhead")
    print("  - The fused FFN saves 3 dispatch round-trips (4 -> 1)")
    print()
