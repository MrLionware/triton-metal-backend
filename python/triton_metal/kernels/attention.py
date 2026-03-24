"""Flash Attention on Apple Metal using simdgroup_matrix hardware MMA.

This module implements the Flash Attention algorithm (Tri Dao, 2022) on Apple
Silicon GPUs via Metal's SIMD-group matrix multiply-accumulate instructions.

Algorithm overview (single-head, per block of Q rows):
    For each block of BLOCK_Q=8 rows of Q:
        Initialise O = 0, m = -inf (row-wise max), l = 0 (row-wise sum)
        For each block of BLOCK_KV=8 columns in K/V:
            S = Q_block @ K_block^T          (8x8 matmul via simdgroup_matrix)
            m_new = max(m, rowmax(S))
            P = exp(S - m_new)
            l = l * exp(m - m_new) + rowsum(P)
            O = O * exp(m - m_new) + P @ V_block  (8x8 matmul via simdgroup_matrix)
            m = m_new
        O = O / l

Each threadgroup contains exactly one SIMD-group (32 threads) and processes
BLOCK_Q=8 rows of Q.  Head dimension d is walked in tiles of 8 for the
Q@K^T and P@V matmuls.

Supported dtypes: float32 only (for now).
"""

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
# MSL kernel source
# ---------------------------------------------------------------------------

FLASH_ATTENTION_MSL = """
#include <metal_stdlib>
using namespace metal;

// Flash Attention kernel -- single head, float32.
//
// Each threadgroup (1 SIMD-group = 32 threads) processes BLOCK_Q=8 rows of Q.
// The inner loop walks over K/V in chunks of BLOCK_KV=8.
//
// Buffers:
//   Q (N x d), K (N x d), V (N x d), O (N x d)
//   N: sequence length, d: head dimension (must be multiple of 8)
//   causal_flag: 0 or 1
//
// Grid: 1-D, threadgroup index = which block of 8 Q rows.

kernel void flash_attention_f32(
    device const float* Q       [[buffer(0)]],
    device const float* K       [[buffer(1)]],
    device const float* V       [[buffer(2)]],
    device float*       O       [[buffer(3)]],
    constant uint& seq_len      [[buffer(4)]],
    constant uint& head_dim     [[buffer(5)]],
    constant uint& causal_flag  [[buffer(6)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint BLOCK = 8;
    const uint q_row_base = tgid * BLOCK;  // first Q row for this threadgroup

    // ---------------------------------------------------------------
    // Threadgroup scratch memory.
    // ---------------------------------------------------------------
    // S_tg: 8x8 scores after Q@K^T
    // P_tg: 8x8 exp(S - m_new) values
    // O_tg: 8 x d running output accumulator
    // m_tg: 8 running row maxima
    // l_tg: 8 running row sums
    // Q_tg: 8 x d block of Q (loaded once)
    // KV_tg: 8 x d block of K or V (loaded per inner iteration)
    // tmp_tg: 8x8 temporary storage for simdgroup_matrix store/load

    // We size these statically for max supported head_dim.
    // head_dim must be <= 512 for this kernel.  Increase if needed.
    threadgroup float S_tg[64];     // 8x8
    threadgroup float P_tg[64];     // 8x8
    threadgroup float O_tg[512*8];  // 8 x head_dim (max 512)
    threadgroup float m_tg[8];      // row maxima
    threadgroup float l_tg[8];      // row sums
    threadgroup float tmp_tg[64];   // 8x8 scratch

    const uint d = head_dim;
    const uint N = seq_len;

    // ---------------------------------------------------------------
    // Initialise m = -inf, l = 0, O = 0
    // ---------------------------------------------------------------
    // 32 threads, 8 rows -- threads 0-7 each handle one row for scalars.
    if (lane < BLOCK) {
        m_tg[lane] = -INFINITY;
        l_tg[lane] = 0.0f;
    }
    // Zero out O_tg (8 x d).  32 threads, d elements per row, 8 rows.
    for (uint idx = lane; idx < BLOCK * d; idx += 32) {
        O_tg[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---------------------------------------------------------------
    // Outer loop: iterate over K/V blocks of BLOCK_KV=8
    // ---------------------------------------------------------------
    uint kv_end = N;
    for (uint kv_base = 0; kv_base < kv_end; kv_base += BLOCK) {

        // -- Causal masking: skip this KV block entirely if all
        //    entries would be masked (kv_base > q_row_base + BLOCK - 1).
        if (causal_flag != 0 && kv_base > q_row_base + BLOCK - 1) {
            break;
        }

        // -------------------------------------------------------
        // Compute S = Q_block @ K_block^T  (8x8)
        //
        // S[i][j] = sum_over_t Q[q_row_base+i, t] * K[kv_base+j, t]
        //
        // We accumulate in a simdgroup_matrix, walking d in steps of 8.
        // For each step:
        //   Load 8x8 tile of Q (rows q_row_base..+7, cols t..t+7)
        //   Load 8x8 tile of K^T (rows t..t+7, cols kv_base..+7)
        //     K^T[t][j] = K[j][t], so the 8x8 block of K^T with
        //     rows t..t+7, cols kv_base..+7  is the *transpose* of
        //     the 8x8 block of K with rows kv_base..+7, cols t..t+7.
        //
        // To form K^T tile for simdgroup_load, we stage the transpose
        // in threadgroup memory.
        // -------------------------------------------------------
        simdgroup_matrix<float, 8, 8> S_acc;
        S_acc = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint t = 0; t < d; t += BLOCK) {
            // Load Q tile directly from device memory.
            simdgroup_matrix<float, 8, 8> q_tile;
            simdgroup_load(q_tile, Q + q_row_base * d + t, d);

            // Load K tile and transpose it in threadgroup memory.
            // K row kv_base+r, col t+c  ->  tmp_tg[c * 8 + r]  (transpose)
            // 32 threads handle 64 elements (2 each).
            for (uint idx = lane; idx < 64; idx += 32) {
                uint r = idx / BLOCK;  // row within the 8x8 block
                uint c = idx % BLOCK;  // col within the 8x8 block
                uint k_row = kv_base + r;
                uint k_col = t + c;
                float val = 0.0f;
                if (k_row < N && k_col < d) {
                    val = K[k_row * d + k_col];
                }
                // Transpose: store at [c][r] = [c * 8 + r]
                tmp_tg[c * BLOCK + r] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> kt_tile;
            simdgroup_load(kt_tile, tmp_tg, BLOCK);
            simdgroup_multiply_accumulate(S_acc, q_tile, kt_tile, S_acc);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store S_acc to threadgroup memory S_tg (8x8, row-major).
        simdgroup_store(S_acc, S_tg, BLOCK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apply scaling by 1/sqrt(d).
        float scale = rsqrt(float(d));
        for (uint idx = lane; idx < 64; idx += 32) {
            S_tg[idx] *= scale;
        }

        // Apply causal mask: set S[i][j] = -inf where kv_base+j > q_row_base+i
        if (causal_flag != 0) {
            for (uint idx = lane; idx < 64; idx += 32) {
                uint i = idx / BLOCK;
                uint j = idx % BLOCK;
                if (kv_base + j > q_row_base + i) {
                    S_tg[idx] = -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // -------------------------------------------------------
        // Online softmax update
        // -------------------------------------------------------
        // Compute row max of S, compare with running max m.
        // Then compute P = exp(S - m_new), update l and O.
        //
        // Use threads 0..7 for the 8 rows.
        // -------------------------------------------------------
        // Step 1: row max of S_tg
        threadgroup float row_max[8];
        if (lane < BLOCK) {
            float rmax = -INFINITY;
            for (uint j = 0; j < BLOCK; j++) {
                rmax = max(rmax, S_tg[lane * BLOCK + j]);
            }
            row_max[lane] = rmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: m_new = max(m, row_max)
        threadgroup float m_new[8];
        threadgroup float alpha[8];   // exp(m_old - m_new)
        if (lane < BLOCK) {
            float m_old = m_tg[lane];
            float mn = max(m_old, row_max[lane]);
            m_new[lane] = mn;
            alpha[lane] = exp(m_old - mn);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: P = exp(S - m_new), row sum of P
        threadgroup float row_sum[8];
        for (uint idx = lane; idx < 64; idx += 32) {
            uint i = idx / BLOCK;
            P_tg[idx] = exp(S_tg[idx] - m_new[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < BLOCK) {
            float rsum = 0.0f;
            for (uint j = 0; j < BLOCK; j++) {
                rsum += P_tg[lane * BLOCK + j];
            }
            row_sum[lane] = rsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: Update l = l * alpha + row_sum
        if (lane < BLOCK) {
            l_tg[lane] = l_tg[lane] * alpha[lane] + row_sum[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 5: Rescale O_tg by alpha (element-wise, per row)
        for (uint idx = lane; idx < BLOCK * d; idx += 32) {
            uint i = idx / d;
            O_tg[idx] *= alpha[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 6: O += P @ V_block
        // P is 8x8, V_block is 8xd.  We do this in 8-wide column tiles of V.
        // For each column tile c of V (width 8):
        //   Accumulate P_mat @ V_tile into an 8x8 result, store to O_tg columns c..c+7.

        // Load P as simdgroup_matrix
        simdgroup_matrix<float, 8, 8> P_mat;
        simdgroup_load(P_mat, P_tg, BLOCK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < d; c += BLOCK) {
            // Load V tile (rows kv_base..+7, cols c..c+7) into tmp_tg
            for (uint idx = lane; idx < 64; idx += 32) {
                uint r = idx / BLOCK;
                uint col = idx % BLOCK;
                uint v_row = kv_base + r;
                uint v_col = c + col;
                float val = 0.0f;
                if (v_row < N && v_col < d) {
                    val = V[v_row * d + v_col];
                }
                tmp_tg[idx] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> V_tile;
            simdgroup_load(V_tile, tmp_tg, BLOCK);

            simdgroup_matrix<float, 8, 8> PV_acc;
            PV_acc = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(PV_acc, P_mat, V_tile, PV_acc);

            // Store PV_acc to tmp_tg, then add to O_tg
            simdgroup_store(PV_acc, tmp_tg, BLOCK);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = lane; idx < 64; idx += 32) {
                uint r = idx / BLOCK;
                uint col = idx % BLOCK;
                O_tg[r * d + c + col] += tmp_tg[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step 7: Update m
        if (lane < BLOCK) {
            m_tg[lane] = m_new[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---------------------------------------------------------------
    // Finalise: O = O / l  and write to device memory
    // ---------------------------------------------------------------
    for (uint idx = lane; idx < BLOCK * d; idx += 32) {
        uint i = idx / d;
        float li = l_tg[i];
        float oi = O_tg[idx];
        uint out_row = q_row_base + (idx / d);
        uint out_col = idx % d;
        if (out_row < N && out_col < d) {
            O[out_row * d + out_col] = oi / li;
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Singleton device / pipeline cache
# ---------------------------------------------------------------------------

_cache: dict = {}


def _get_pipeline():
    """Return (device, pipeline), compiling the MSL kernel on first call."""
    cache_key = "flash_attn_f32"
    if cache_key not in _cache:
        device = get_metal_device()
        library = compile_metal_source(device, FLASH_ATTENTION_MSL)
        pipeline = create_compute_pipeline(device, library, "flash_attention_f32")
        _cache["device"] = device
        _cache[cache_key] = pipeline
    return _cache["device"], _cache[cache_key]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pad_to_multiple(arr: np.ndarray, mult: int) -> np.ndarray:
    """Pad a 2-D array so both dimensions are multiples of *mult*."""
    rows, cols = arr.shape
    pad_rows = (mult - rows % mult) % mult
    pad_cols = (mult - cols % mult) % mult
    if pad_rows == 0 and pad_cols == 0:
        return arr
    return np.pad(arr, ((0, pad_rows), (0, pad_cols)), mode="constant")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def metal_flash_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
) -> np.ndarray:
    """Flash Attention on Apple Metal GPU.

    Implements the Flash Attention algorithm (Tri Dao, 2022) using Apple
    Silicon's SIMD-group matrix multiply-accumulate instructions for the
    8x8 matmul tiles.

    Args:
        q: Query matrix, shape ``(N, d)`` or ``(B, N, d)``.
        k: Key matrix, same shape as *q*.
        v: Value matrix, same shape as *q*.
        causal: If ``True``, apply causal (lower-triangular) masking so that
            position *i* cannot attend to positions *j > i*.

    Returns:
        Output matrix, same shape as *q* (float32).
    """
    # --- Handle batch dimension ---
    batched = q.ndim == 3
    if batched:
        B = q.shape[0]
        results = []
        for b in range(B):
            results.append(metal_flash_attention(q[b], k[b], v[b], causal=causal))
        return np.stack(results, axis=0)

    assert q.ndim == 2 and k.ndim == 2 and v.ndim == 2, "Inputs must be 2-D"
    assert q.shape == k.shape == v.shape, (
        f"Shape mismatch: q={q.shape}, k={k.shape}, v={v.shape}"
    )

    orig_N, orig_d = q.shape

    # Ensure float32 and C-contiguous
    q = np.ascontiguousarray(q, dtype=np.float32)
    k = np.ascontiguousarray(k, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)

    # Pad to multiples of 8
    q_pad = _pad_to_multiple(q, 8)
    k_pad = _pad_to_multiple(k, 8)
    v_pad = _pad_to_multiple(v, 8)

    N, d = q_pad.shape

    device, pipeline = _get_pipeline()

    # Create Metal buffers
    buf_q = create_buffer(device, q_pad.nbytes, q_pad)
    buf_k = create_buffer(device, k_pad.nbytes, k_pad)
    buf_v = create_buffer(device, v_pad.nbytes, v_pad)

    o_pad = np.zeros((N, d), dtype=np.float32)
    buf_o = create_buffer(device, o_pad.nbytes, o_pad)

    buf_N = create_buffer(device, 4, np.array([N], dtype=np.uint32))
    buf_d = create_buffer(device, 4, np.array([d], dtype=np.uint32))
    buf_causal = create_buffer(
        device, 4, np.array([1 if causal else 0], dtype=np.uint32)
    )

    # Dispatch
    queue = device.newCommandQueue()
    cmd_buffer = queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)

    encoder.setBuffer_offset_atIndex_(buf_q, 0, 0)
    encoder.setBuffer_offset_atIndex_(buf_k, 0, 1)
    encoder.setBuffer_offset_atIndex_(buf_v, 0, 2)
    encoder.setBuffer_offset_atIndex_(buf_o, 0, 3)
    encoder.setBuffer_offset_atIndex_(buf_N, 0, 4)
    encoder.setBuffer_offset_atIndex_(buf_d, 0, 5)
    encoder.setBuffer_offset_atIndex_(buf_causal, 0, 6)

    # One threadgroup per block of 8 Q rows.
    num_q_blocks = N // 8
    threadgroups = Metal.MTLSizeMake(num_q_blocks, 1, 1)
    threads_per_tg = Metal.MTLSizeMake(32, 1, 1)  # 1 SIMD-group

    # Threadgroup memory: the kernel uses statically declared threadgroup arrays,
    # so we don't need to set threadgroup memory length explicitly here.
    # However, we need enough threadgroup memory for the arrays declared.
    # The largest is O_tg = 8 * 512 * 4 = 16384 bytes.  Metal should handle
    # this automatically from the static declarations.

    encoder.dispatchThreadgroups_threadsPerThreadgroup_(threadgroups, threads_per_tg)
    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(
            f"Metal command buffer error: {cmd_buffer.error()}"
        )

    # Read back and trim padding
    result = read_buffer(buf_o, np.float32, N * d).reshape(N, d)
    return result[:orig_N, :orig_d]


# ---------------------------------------------------------------------------
# Reference implementation (for testing)
# ---------------------------------------------------------------------------


def reference_attention(q, k, v, causal=False):
    """Standard scaled dot-product attention (NumPy) for correctness checking.

    Args:
        q: Query matrix, shape ``(N, d)``.
        k: Key matrix, shape ``(N, d)``.
        v: Value matrix, shape ``(N, d)``.
        causal: If ``True``, apply causal masking.

    Returns:
        Output matrix, shape ``(N, d)``.
    """
    d = q.shape[-1]
    scores = q @ k.T / np.sqrt(d)
    if causal:
        mask = np.triu(np.ones_like(scores, dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = attn / attn.sum(axis=-1, keepdims=True)
    return attn @ v


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(42)

    def _run_test(name, N, d, causal=False, rtol=1e-2, atol=1e-3):
        print(f"  {name}: N={N}, d={d}, causal={causal} ... ", end="", flush=True)
        q = np.random.randn(N, d).astype(np.float32) * 0.5
        k = np.random.randn(N, d).astype(np.float32) * 0.5
        v = np.random.randn(N, d).astype(np.float32) * 0.5

        ref = reference_attention(q, k, v, causal=causal)
        out = metal_flash_attention(q, k, v, causal=causal)

        if not np.allclose(ref, out, rtol=rtol, atol=atol):
            max_diff = np.max(np.abs(ref - out))
            mean_diff = np.mean(np.abs(ref - out))
            print(f"FAILED  (max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f})")
            # Print first few mismatching elements for debugging
            diff = np.abs(ref - out)
            worst_idx = np.unravel_index(np.argmax(diff), diff.shape)
            print(f"    Worst at {worst_idx}: ref={ref[worst_idx]:.6f}, "
                  f"out={out[worst_idx]:.6f}")
            return False
        else:
            max_diff = np.max(np.abs(ref - out))
            print(f"PASSED  (max_diff={max_diff:.6f})")
            return True

    print("Flash Attention Metal kernel tests")
    print("=" * 60)

    passed = 0
    total = 0

    # Test 1: Small exact (N=8, d=8) -- single tile, no loop
    total += 1
    if _run_test("Test 1 (small)", N=8, d=8):
        passed += 1

    # Test 2: Medium (N=64, d=32)
    total += 1
    if _run_test("Test 2 (medium)", N=64, d=32):
        passed += 1

    # Test 3: Larger (N=128, d=64)
    total += 1
    if _run_test("Test 3 (larger)", N=128, d=64):
        passed += 1

    # Test 4: Causal masking (N=64, d=32)
    total += 1
    if _run_test("Test 4 (causal)", N=64, d=32, causal=True):
        passed += 1

    # Test 5: Causal masking small (N=8, d=8)
    total += 1
    if _run_test("Test 5 (causal small)", N=8, d=8, causal=True):
        passed += 1

    # Test 6: Non-square dimensions (N=16, d=64)
    total += 1
    if _run_test("Test 6 (non-square)", N=16, d=64):
        passed += 1

    print("=" * 60)
    print(f"Results: {passed}/{total} tests passed")
    if passed == total:
        print("All tests passed!")
    else:
        print("Some tests FAILED.")
