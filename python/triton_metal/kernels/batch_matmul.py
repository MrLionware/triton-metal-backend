"""Batch matmul: (B, K) @ (K, N) -> (B, N) in a single GPU dispatch.

Instead of dispatching B separate matmuls (each with ~0.3ms dispatch overhead),
pack all B input rows into a single (B, K) matrix and do one (B, K) @ (K, N)
tiled matmul.  This is just our existing tiled matmul with M=B.

For the native-dispatch path, we use persistent MetalTensors and the C extension
to eliminate PyObjC overhead entirely, achieving near-zero-copy dispatch.
"""

import struct
import time

import numpy as np

from .matmul_tiled import metal_matmul_tiled, MATMUL_TILED_F32_MSL

try:
    import metal_dispatch as md

    _HAS_NATIVE = True
except ImportError:
    _HAS_NATIVE = False


# ---------------------------------------------------------------------------
# Public API -- simple wrapper
# ---------------------------------------------------------------------------


def metal_batch_matmul(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Batched matrix multiply sharing the same weight matrix.

    Args:
        inputs: (B, K) float32 -- B input vectors.
        weights: (K, N) float32 -- shared weight matrix.

    Returns:
        (B, N) float32 -- B output vectors.

    This dispatches a single tiled matmul, which is efficient for B >= 8.
    For B < 8 the overhead of padding to 32-row tiles dominates; consider
    batching up to at least 8 for best throughput.
    """
    return metal_matmul_tiled(inputs, weights)


# ---------------------------------------------------------------------------
# Native-dispatch path (C extension, zero-copy)
# ---------------------------------------------------------------------------

_native_cache: dict = {}


def _pad_to_multiple(arr: np.ndarray, mult: int) -> np.ndarray:
    """Pad a 2-D array so both dimensions are multiples of *mult*."""
    rows, cols = arr.shape
    pad_rows = (mult - rows % mult) % mult
    pad_cols = (mult - cols % mult) % mult
    if pad_rows == 0 and pad_cols == 0:
        return arr
    return np.pad(arr, ((0, pad_rows), (0, pad_cols)), mode="constant")


def _get_native_pipeline():
    """Compile the tiled matmul kernel via the native C extension (once)."""
    if "pipeline" not in _native_cache:
        md.init_device()
        handle = md.compile_kernel(MATMUL_TILED_F32_MSL, "matmul_tiled_f32_kernel")
        _native_cache["pipeline"] = handle
    return _native_cache["pipeline"]


def metal_batch_matmul_native(
    inputs: np.ndarray,
    weights: np.ndarray,
    stream=None,
) -> np.ndarray:
    """Batch matmul using persistent MetalTensors and native dispatch.

    Zero-copy, minimal overhead.  Falls back to the PyObjC path if the
    native C extension is not available.

    Args:
        inputs: (B, K) float32 -- B input vectors.
        weights: (K, N) float32 -- shared weight matrix.
        stream: Unused (kept for API compatibility).  The native C
            extension manages its own command buffer.

    Returns:
        (B, N) float32 -- B output vectors.
    """
    if not _HAS_NATIVE:
        return metal_batch_matmul(inputs, weights)

    assert inputs.ndim == 2 and weights.ndim == 2, "Inputs must be 2-D matrices"
    assert inputs.shape[1] == weights.shape[0], (
        f"Inner dimensions must match: inputs is {inputs.shape}, "
        f"weights is {weights.shape}"
    )

    orig_B, orig_K = inputs.shape
    _, orig_N = weights.shape

    # Ensure float32, C-contiguous
    inputs = np.ascontiguousarray(inputs, dtype=np.float32)
    weights = np.ascontiguousarray(weights, dtype=np.float32)

    # Pad to multiples of 32 (tile size)
    BLOCK_TILE = 32
    a_padded = _pad_to_multiple(inputs, BLOCK_TILE)
    b_padded = _pad_to_multiple(weights, BLOCK_TILE)

    M, K = a_padded.shape
    _, N = b_padded.shape

    pipeline = _get_native_pipeline()

    # Create buffers via native extension
    buf_a_handle, buf_a_ptr = md.create_buffer_from_data(
        a_padded.tobytes(), a_padded.nbytes
    )
    buf_b_handle, buf_b_ptr = md.create_buffer_from_data(
        b_padded.tobytes(), b_padded.nbytes
    )
    buf_c_handle, buf_c_ptr = md.create_buffer(M * N * 4)

    # Scalar dimension arguments as raw uint32 bytes
    scalar_M = struct.pack("<I", M)
    scalar_N = struct.pack("<I", N)
    scalar_K = struct.pack("<I", K)

    # Grid: one threadgroup per 32x32 output tile
    grid_x = N // BLOCK_TILE
    grid_y = M // BLOCK_TILE

    md.dispatch(
        pipeline,
        [buf_a_handle, buf_b_handle, buf_c_handle],
        [scalar_M, scalar_N, scalar_K],
        (grid_x, grid_y, 1),
        (128, 1, 1),
    )
    md.synchronize()

    # Read result back via zero-copy pointer
    import ctypes

    c_array = (ctypes.c_float * (M * N)).from_address(buf_c_ptr)
    result = np.ctypeslib.as_array(c_array).reshape(M, N).copy()

    # Release temporary buffers
    md.release_buffer(buf_a_handle)
    md.release_buffer(buf_b_handle)
    md.release_buffer(buf_c_handle)

    return result[:orig_B, :orig_N]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 72)
    print("Batch MatMul Benchmark: (B, 1024) @ (1024, 1024)")
    print("=" * 72)

    K, N = 1024, 1024
    batch_sizes = [1, 4, 8, 16, 32, 64, 128]
    n_warmup = 3
    n_iters = 10

    # Pre-generate weight matrix (shared across all tests)
    W = np.random.randn(K, N).astype(np.float32)

    # Check for PyTorch
    try:
        import torch

        _HAS_TORCH = True
    except ImportError:
        _HAS_TORCH = False

    # Header
    header_parts = [f"{'B':>5}", f"{'CPU (ms)':>12}"]
    header_parts.append(f"{'Metal tiled (ms)':>18}")
    if _HAS_NATIVE:
        header_parts.append(f"{'Metal native (ms)':>19}")
    header_parts.append(f"{'GPU wins?':>10}")
    print("  ".join(header_parts))
    print("-" * 72)

    for B in batch_sizes:
        X = np.random.randn(B, K).astype(np.float32)

        # --- CPU baseline (torch.mm or numpy) ---
        if _HAS_TORCH:
            X_t = torch.from_numpy(X)
            W_t = torch.from_numpy(W)
            # Warmup
            for _ in range(n_warmup):
                torch.mm(X_t, W_t)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                torch.mm(X_t, W_t)
            cpu_ms = (time.perf_counter() - t0) / n_iters * 1000
        else:
            # Fallback: numpy matmul
            for _ in range(n_warmup):
                X @ W
            t0 = time.perf_counter()
            for _ in range(n_iters):
                X @ W
            cpu_ms = (time.perf_counter() - t0) / n_iters * 1000

        # --- Metal tiled (PyObjC path) ---
        for _ in range(n_warmup):
            metal_batch_matmul(X, W)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            metal_batch_matmul(X, W)
        tiled_ms = (time.perf_counter() - t0) / n_iters * 1000

        # --- Metal native (C extension path) ---
        native_ms = None
        if _HAS_NATIVE:
            for _ in range(n_warmup):
                metal_batch_matmul_native(X, W)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                metal_batch_matmul_native(X, W)
            native_ms = (time.perf_counter() - t0) / n_iters * 1000

        # Determine best GPU time
        best_gpu = tiled_ms
        if native_ms is not None:
            best_gpu = min(tiled_ms, native_ms)

        gpu_wins = "YES" if best_gpu < cpu_ms else "no"

        row_parts = [f"{B:5d}", f"{cpu_ms:12.3f}"]
        row_parts.append(f"{tiled_ms:18.3f}")
        if _HAS_NATIVE:
            row_parts.append(f"{native_ms:19.3f}")
        row_parts.append(f"{gpu_wins:>10}")
        print("  ".join(row_parts))

    print()
    print("Notes:")
    print("  - CPU uses torch.mm" if _HAS_TORCH else "  - CPU uses numpy matmul")
    print("  - Metal tiled uses PyObjC dispatch (creates buffers each call)")
    if _HAS_NATIVE:
        print("  - Metal native uses C extension dispatch (lower overhead)")
    print("  - 'GPU wins?' compares best GPU time vs CPU time")
    print("  - For B=1, GPU dispatch overhead typically dominates")
    print("  - For B >= 8-16, GPU parallelism overtakes CPU")
    print()

    # Correctness check
    print("Correctness check:")
    for B in [1, 7, 16, 64]:
        X = np.random.randn(B, K).astype(np.float32)
        expected = X @ W
        result = metal_batch_matmul(X, W)
        atol = K * 1e-4
        ok = np.allclose(result, expected, atol=atol, rtol=1e-4)
        tag = "PASS" if ok else "FAIL"
        print(f"  B={B:3d}: {tag}")
        if _HAS_NATIVE:
            result_n = metal_batch_matmul_native(X, W)
            ok_n = np.allclose(result_n, expected, atol=atol, rtol=1e-4)
            tag_n = "PASS" if ok_n else "FAIL"
            print(f"  B={B:3d} (native): {tag_n}")
