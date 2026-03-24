"""Tiled matrix multiplication on Apple Metal using simdgroup_matrix hardware MMA.

This module provides an optimized ``metal_matmul_tiled`` function that computes
C = A @ B on the GPU using Apple Silicon's SIMD-group matrix multiply-accumulate
instructions with explicit threadgroup memory (shared memory) tiling.

**Tiling strategy:**
- BLOCK_M = 32, BLOCK_N = 32, BLOCK_K = 8
- Each threadgroup computes a 32x32 output tile of C
- Each threadgroup has 4 SIMD-groups (128 threads)
- Each SIMD-group computes an 8x32 sub-tile using four 8x8 simdgroup_matrix MMA ops
- The K dimension is walked in chunks of BLOCK_K = 8

**Memory hierarchy:**
1. Load BLOCK_M x BLOCK_K tile of A into threadgroup memory (shared)
2. Load BLOCK_K x BLOCK_N tile of B into threadgroup memory (shared)
3. Each SIMD-group loads its 8x8 operands from threadgroup memory
4. simdgroup_multiply_accumulate for the 8x8 MMA
5. After all K iterations, store the 32x32 result back to device memory

This replaces the simple 8x8-per-threadgroup matmul (~41.8 GFLOPS) with a tiled
version targeting 150+ GFLOPS on Apple Silicon.
"""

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


# ---------------------------------------------------------------------------
# MSL kernel source -- tiled float32 matmul
# ---------------------------------------------------------------------------

MATMUL_TILED_F32_MSL = """
#include <metal_stdlib>
using namespace metal;

constant uint BLOCK_M = 32;
constant uint BLOCK_N = 32;
constant uint BLOCK_K = 8;

kernel void matmul_tiled_f32_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint  simd_idx         [[simdgroup_index_in_threadgroup]],
    uint  simd_lane        [[thread_index_in_simdgroup]]
) {
    // Compute linear thread index within the threadgroup from SIMD-group index
    // and lane: tid = simd_idx * 32 + simd_lane
    uint tid = simd_idx * 32 + simd_lane;

    // Threadgroup shared memory for A and B tiles
    threadgroup float As[BLOCK_M * BLOCK_K];  // 32x8 = 256 floats
    threadgroup float Bs[BLOCK_K * BLOCK_N];  // 8x32 = 256 floats

    uint tile_row = tgid.y;  // which 32-row block of C
    uint tile_col = tgid.x;  // which 32-col block of C

    // Each SIMD-group handles one 8-row strip of the 32x32 tile.
    // simd_idx 0: rows 0-7, simd_idx 1: rows 8-15, etc.
    uint sub_row = simd_idx * 8;

    // Initialize 8x8 accumulators -- each SIMD-group has 4 accumulators
    // covering columns [0:8], [8:16], [16:24], [24:32]
    simdgroup_matrix<float, 8, 8> acc0(0.0f);
    simdgroup_matrix<float, 8, 8> acc1(0.0f);
    simdgroup_matrix<float, 8, 8> acc2(0.0f);
    simdgroup_matrix<float, 8, 8> acc3(0.0f);

    simdgroup_matrix<float, 8, 8> a_mat;
    simdgroup_matrix<float, 8, 8> b_mat0, b_mat1, b_mat2, b_mat3;

    // Loop over K dimension in chunks of BLOCK_K
    for (uint k_start = 0; k_start < K; k_start += BLOCK_K) {
        // --- Cooperatively load A tile [BLOCK_M x BLOCK_K] into shared memory ---
        // 128 threads, 32*8 = 256 elements -> 2 elements per thread
        for (uint idx = tid; idx < BLOCK_M * BLOCK_K; idx += 128) {
            uint row = idx / BLOCK_K;
            uint col = idx % BLOCK_K;
            uint global_row = tile_row * BLOCK_M + row;
            uint global_col = k_start + col;
            As[idx] = (global_row < M && global_col < K)
                          ? A[global_row * K + global_col]
                          : 0.0f;
        }

        // --- Cooperatively load B tile [BLOCK_K x BLOCK_N] into shared memory ---
        // 128 threads, 8*32 = 256 elements -> 2 elements per thread
        for (uint idx = tid; idx < BLOCK_K * BLOCK_N; idx += 128) {
            uint row = idx / BLOCK_N;
            uint col = idx % BLOCK_N;
            uint global_row = k_start + row;
            uint global_col = tile_col * BLOCK_N + col;
            Bs[idx] = (global_row < K && global_col < N)
                          ? B[global_row * N + global_col]
                          : 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Load A sub-tile for this SIMD-group: 8x8 from As ---
        // As is row-major BLOCK_M x BLOCK_K, so stride between rows = BLOCK_K = 8
        simdgroup_load(a_mat, As + sub_row * BLOCK_K, BLOCK_K);

        // --- Load B sub-tiles: four 8x8 blocks covering columns 0-31 ---
        // Bs is row-major BLOCK_K x BLOCK_N, so stride between rows = BLOCK_N = 32
        // Offset by column to select each 8-column sub-block
        simdgroup_load(b_mat0, Bs + 0,  BLOCK_N);   // cols 0-7
        simdgroup_load(b_mat1, Bs + 8,  BLOCK_N);   // cols 8-15
        simdgroup_load(b_mat2, Bs + 16, BLOCK_N);   // cols 16-23
        simdgroup_load(b_mat3, Bs + 24, BLOCK_N);   // cols 24-31

        // --- MMA: accumulate 8x8 products ---
        simdgroup_multiply_accumulate(acc0, a_mat, b_mat0, acc0);
        simdgroup_multiply_accumulate(acc1, a_mat, b_mat1, acc1);
        simdgroup_multiply_accumulate(acc2, a_mat, b_mat2, acc2);
        simdgroup_multiply_accumulate(acc3, a_mat, b_mat3, acc3);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // --- Store results: each SIMD-group stores its 8x32 strip ---
    // C is row-major M x N, so stride between rows = N
    uint out_row = tile_row * BLOCK_M + sub_row;
    uint out_col = tile_col * BLOCK_N;

    if (out_row + 8 <= M && out_col + 32 <= N) {
        device float* out_ptr = C + out_row * N + out_col;
        simdgroup_store(acc0, out_ptr + 0,  N);   // cols [out_col +  0 : out_col +  8)
        simdgroup_store(acc1, out_ptr + 8,  N);   // cols [out_col +  8 : out_col + 16)
        simdgroup_store(acc2, out_ptr + 16, N);   // cols [out_col + 16 : out_col + 24)
        simdgroup_store(acc3, out_ptr + 24, N);   // cols [out_col + 24 : out_col + 32)
    }
}
"""


# ---------------------------------------------------------------------------
# Singleton device / pipeline cache
# ---------------------------------------------------------------------------

_cache: dict = {}


def _get_pipeline():
    """Return (device, pipeline), compiling the MSL kernel on first call."""
    cache_key = "pipeline_tiled_f32"
    if cache_key not in _cache:
        device = get_metal_device()
        library = compile_metal_source(device, MATMUL_TILED_F32_MSL)
        pipeline = create_compute_pipeline(device, library, "matmul_tiled_f32_kernel")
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


def metal_matmul_tiled(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Optimized tiled matrix multiply using threadgroup memory.

    Computes C = A @ B on the Apple Metal GPU using SIMD-group matrix MMA
    instructions with 32x32 output tiles and threadgroup shared memory.

    Args:
        a: ``(M, K)`` float32 matrix.
        b: ``(K, N)`` float32 matrix.

    Returns:
        ``(M, N)`` float32 result matrix.
    """
    assert a.ndim == 2 and b.ndim == 2, "Inputs must be 2-D matrices"
    assert a.shape[1] == b.shape[0], (
        f"Inner dimensions must match: a is {a.shape}, b is {b.shape}"
    )

    orig_M, orig_K = a.shape
    _, orig_N = b.shape

    # Ensure float32, C-contiguous
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)

    # Pad to multiples of 32 (BLOCK_M/BLOCK_N tile size)
    # K must be a multiple of BLOCK_K = 8
    BLOCK_TILE = 32
    BLOCK_K = 8

    a_padded = _pad_to_multiple(a, BLOCK_TILE)
    b_padded = _pad_to_multiple(b, BLOCK_TILE)

    # Further ensure K dimension is a multiple of BLOCK_K (already guaranteed
    # by padding to 32, since 32 is a multiple of 8)
    M, K = a_padded.shape
    _, N = b_padded.shape

    device, pipeline = _get_pipeline()

    # Create Metal buffers
    buf_a = create_buffer(device, a_padded.nbytes, a_padded)
    buf_b = create_buffer(device, b_padded.nbytes, b_padded)
    c_padded = np.zeros((M, N), dtype=np.float32)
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

    # Grid: one threadgroup per 32x32 output tile
    grid_x = N // BLOCK_TILE  # number of column tiles
    grid_y = M // BLOCK_TILE  # number of row tiles
    threadgroups = Metal.MTLSizeMake(grid_x, grid_y, 1)
    # 4 SIMD-groups x 32 threads = 128 threads per threadgroup
    threads_per_tg = Metal.MTLSizeMake(128, 1, 1)

    encoder.dispatchThreadgroups_threadsPerThreadgroup_(threadgroups, threads_per_tg)
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(f"Metal command buffer error: {cmd_buffer.error()}")

    # Read back and trim padding
    result = read_buffer(buf_c, np.float32, M * N).reshape(M, N)
    return result[:orig_M, :orig_N]


# ---------------------------------------------------------------------------
# Self-test and benchmark
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Tiled Metal MatMul -- Correctness Tests")
    print("=" * 60)

    all_passed = True

    for size in [8, 32, 64, 128, 256, 512]:
        # Square matrices
        a = np.random.randn(size, size).astype(np.float32)
        b = np.random.randn(size, size).astype(np.float32)
        expected = a @ b
        result = metal_matmul_tiled(a, b)
        # Use a tolerance relative to matrix size (accumulated FP error grows with K)
        atol = size * 1e-4
        rtol = 1e-4
        if np.allclose(result, expected, atol=atol, rtol=rtol):
            print(f"  [{size:4d} x {size:4d}] PASS")
        else:
            max_err = np.max(np.abs(result - expected))
            print(f"  [{size:4d} x {size:4d}] FAIL  (max error: {max_err:.6e})")
            all_passed = False

    # Non-square matrix tests
    for M, K, N in [(17, 33, 25), (1, 64, 1), (100, 200, 150), (31, 31, 31)]:
        a = np.random.randn(M, K).astype(np.float32)
        b = np.random.randn(K, N).astype(np.float32)
        expected = a @ b
        result = metal_matmul_tiled(a, b)
        atol = K * 1e-4
        rtol = 1e-4
        if np.allclose(result, expected, atol=atol, rtol=rtol):
            print(f"  [{M:4d} x {K:4d}] @ [{K:4d} x {N:4d}] PASS")
        else:
            max_err = np.max(np.abs(result - expected))
            print(f"  [{M:4d} x {K:4d}] @ [{K:4d} x {N:4d}] FAIL  (max error: {max_err:.6e})")
            all_passed = False

    if all_passed:
        print("\nAll correctness tests passed.\n")
    else:
        print("\nSome tests FAILED.\n")

    print("=" * 60)
    print("Tiled Metal MatMul -- Benchmark")
    print("=" * 60)

    for size in [256, 512, 1024, 2048]:
        a = np.random.randn(size, size).astype(np.float32)
        b = np.random.randn(size, size).astype(np.float32)

        # Warmup
        for _ in range(3):
            metal_matmul_tiled(a, b)

        # Timed runs
        n_iters = 10
        start = time.perf_counter()
        for _ in range(n_iters):
            metal_matmul_tiled(a, b)
        elapsed = time.perf_counter() - start

        avg_ms = (elapsed / n_iters) * 1000
        flops = 2.0 * size * size * size  # 2*M*N*K FLOPs for matmul
        gflops = (flops / (elapsed / n_iters)) / 1e9

        print(f"  [{size:4d} x {size:4d}]  avg: {avg_ms:8.3f} ms  {gflops:8.1f} GFLOPS")

    print()
