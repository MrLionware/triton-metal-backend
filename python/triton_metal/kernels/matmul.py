"""Tiled matrix multiplication on Apple Metal using simdgroup_matrix hardware MMA.

This module provides a standalone ``metal_matmul`` function that computes
C = A @ B on the GPU using Apple Silicon's SIMD-group matrix multiply-accumulate
instructions.

Supported dtypes:
- **float32**: ``simdgroup_matrix<float, 8, 8>`` for inputs and accumulator.
- **float16**: ``simdgroup_matrix<half, 8, 8>`` for inputs, with a
  ``simdgroup_matrix<float, 8, 8>`` accumulator for numerical stability.
  The FP32 accumulator result is converted back to FP16 on store.

Each threadgroup contains exactly one SIMD-group (32 threads) and computes an
8x8 output tile.  The K dimension is walked in steps of 8, loading 8x8 blocks
of A and B with ``simdgroup_load`` and accumulating with
``simdgroup_multiply_accumulate``.

For matrices whose dimensions are not multiples of 8, the inputs are padded to
the next multiple of 8 before dispatch and the result is trimmed afterward.
"""

import struct
import numpy as np

import Metal

from triton_metal.metal_utils import (
    get_metal_device,
    compile_metal_source,
    create_compute_pipeline,
    create_buffer,
    read_buffer,
)


# ---------------------------------------------------------------------------
# MSL kernel sources
# ---------------------------------------------------------------------------

MATMUL_F32_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void matmul_f32_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid   [[threadgroup_position_in_grid]],
    uint  simd_lane [[thread_index_in_simdgroup]]
) {
    // Each threadgroup is one SIMD-group (32 threads) computing an 8x8 tile.
    const uint row_base = tgid.y * 8;
    const uint col_base = tgid.x * 8;

    simdgroup_matrix<float, 8, 8> acc;
    acc = simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<float, 8, 8> a_mat;
    simdgroup_matrix<float, 8, 8> b_mat;

    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(a_mat, A + row_base * K + k, K);
        simdgroup_load(b_mat, B + k * N + col_base, N);
        simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
    }

    simdgroup_store(acc, C + row_base * N + col_base, N);
}
"""

MATMUL_F16_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void matmul_f16_kernel(
    device const half* A  [[buffer(0)]],
    device const half* B  [[buffer(1)]],
    device half* C        [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid   [[threadgroup_position_in_grid]],
    uint  simd_lane [[thread_index_in_simdgroup]]
) {
    // Each threadgroup is one SIMD-group (32 threads) computing an 8x8 tile.
    const uint row_base = tgid.y * 8;
    const uint col_base = tgid.x * 8;

    // Accumulate in FP32 for numerical stability.
    simdgroup_matrix<float, 8, 8> acc;
    acc = simdgroup_matrix<float, 8, 8>(0.0f);

    simdgroup_matrix<half, 8, 8> a_mat;
    simdgroup_matrix<half, 8, 8> b_mat;

    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(a_mat, A + row_base * K + k, K);
        simdgroup_load(b_mat, B + k * N + col_base, N);
        simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
    }

    // Convert the FP32 accumulator back to FP16 for the output.
    // We store to a temporary FP32 region, then convert element-wise.
    // However, simdgroup_store with a float matrix into a half pointer is
    // not directly supported. Instead, store to threadgroup float memory
    // and convert. For simplicity and correctness, we use an intermediate
    // half matrix.
    simdgroup_matrix<half, 8, 8> c_mat;
    // Copy acc to c_mat with implicit float->half conversion via a
    // temporary float buffer in threadgroup memory.
    threadgroup float tmp_f32[64];
    simdgroup_store(acc, tmp_f32, 8);
    // Now load back as half after converting
    threadgroup half tmp_f16[64];
    // Each thread in the SIMD-group converts one or two elements.
    // With 32 threads and 64 elements, each thread converts 2 elements.
    tmp_f16[simd_lane * 2]     = static_cast<half>(tmp_f32[simd_lane * 2]);
    tmp_f16[simd_lane * 2 + 1] = static_cast<half>(tmp_f32[simd_lane * 2 + 1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(c_mat, tmp_f16, 8);
    simdgroup_store(c_mat, C + row_base * N + col_base, N);
}
"""


# ---------------------------------------------------------------------------
# Singleton device / pipeline cache
# ---------------------------------------------------------------------------

_cache: dict = {}


def _get_pipeline(dtype_key: str = "f32"):
    """Return (device, pipeline), compiling the MSL kernel on first call.

    Parameters
    ----------
    dtype_key : str
        ``"f32"`` for float32 or ``"f16"`` for float16.
    """
    cache_key = f"pipeline_{dtype_key}"
    if cache_key not in _cache:
        device = get_metal_device()
        if dtype_key == "f16":
            msl_source = MATMUL_F16_MSL
            kernel_name = "matmul_f16_kernel"
        else:
            msl_source = MATMUL_F32_MSL
            kernel_name = "matmul_f32_kernel"
        library = compile_metal_source(device, msl_source)
        pipeline = create_compute_pipeline(device, library, kernel_name)
        _cache["device"] = device
        _cache[cache_key] = pipeline
    return _cache["device"], _cache[cache_key]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _pad_to_multiple(arr: np.ndarray, mult: int) -> np.ndarray:
    """Pad a 2-D array so both dimensions are multiples of *mult*."""
    rows, cols = arr.shape
    pad_rows = (mult - rows % mult) % mult
    pad_cols = (mult - cols % mult) % mult
    if pad_rows == 0 and pad_cols == 0:
        return arr
    return np.pad(arr, ((0, pad_rows), (0, pad_cols)), mode="constant")


def metal_matmul(a: np.ndarray, b: np.ndarray, dtype=None) -> np.ndarray:
    """Matrix multiply *a* @ *b* on the Apple Metal GPU using simdgroup_matrix.

    Args:
        a: ``(M, K)`` matrix (float32 or float16).
        b: ``(K, N)`` matrix (float32 or float16).
        dtype: Numpy dtype for the computation. If ``None``, auto-detected
            from the input arrays. Supported values: ``np.float32``,
            ``np.float16``.

    Returns:
        ``(M, N)`` result matrix with the same dtype as the inputs (or the
        explicitly specified *dtype*).
    """
    assert a.ndim == 2 and b.ndim == 2, "Inputs must be 2-D matrices"
    assert a.shape[1] == b.shape[0], (
        f"Inner dimensions must match: a is {a.shape}, b is {b.shape}"
    )

    # Determine working dtype
    if dtype is None:
        # Auto-detect: use float16 if both inputs are float16, else float32
        if a.dtype == np.float16 and b.dtype == np.float16:
            dtype = np.float16
        else:
            dtype = np.float32

    dtype = np.dtype(dtype)
    use_fp16 = dtype == np.float16

    orig_M, orig_K = a.shape
    _, orig_N = b.shape

    # Ensure correct dtype and C-contiguous layout
    a = np.ascontiguousarray(a, dtype=dtype)
    b = np.ascontiguousarray(b, dtype=dtype)

    # Pad to multiples of 8 for the SIMD-group tile size
    a_padded = _pad_to_multiple(a, 8)
    b_padded = _pad_to_multiple(b, 8)

    M, K = a_padded.shape
    _, N = b_padded.shape

    dtype_key = "f16" if use_fp16 else "f32"
    device, pipeline = _get_pipeline(dtype_key)

    # Create Metal buffers
    buf_a = create_buffer(device, a_padded.nbytes, a_padded)
    buf_b = create_buffer(device, b_padded.nbytes, b_padded)
    c_padded = np.zeros((M, N), dtype=dtype)
    buf_c = create_buffer(device, c_padded.nbytes, c_padded)

    # Scalar dimension buffers
    buf_M = create_buffer(device, 4, np.array([M], dtype=np.uint32))
    buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
    buf_K = create_buffer(device, 4, np.array([K], dtype=np.uint32))

    # Dispatch
    queue = device.newCommandQueue()
    cmd_buffer = queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)

    encoder.setBuffer_offset_atIndex_(buf_a, 0, 0)
    encoder.setBuffer_offset_atIndex_(buf_b, 0, 1)
    encoder.setBuffer_offset_atIndex_(buf_c, 0, 2)
    encoder.setBuffer_offset_atIndex_(buf_M, 0, 3)
    encoder.setBuffer_offset_atIndex_(buf_N, 0, 4)
    encoder.setBuffer_offset_atIndex_(buf_K, 0, 5)

    # Grid: one threadgroup per 8x8 output tile
    grid_x = N // 8  # number of column tiles
    grid_y = M // 8  # number of row tiles
    threadgroups = Metal.MTLSizeMake(grid_x, grid_y, 1)
    threads_per_tg = Metal.MTLSizeMake(32, 1, 1)  # one SIMD-group = 32 threads

    encoder.dispatchThreadgroups_threadsPerThreadgroup_(threadgroups, threads_per_tg)
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(f"Metal command buffer error: {cmd_buffer.error()}")

    # Read back and trim padding
    result = read_buffer(buf_c, dtype, M * N).reshape(M, N)
    return result[:orig_M, :orig_N]
