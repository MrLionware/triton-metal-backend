"""
Layer Normalization on Apple Metal GPU.

Implements: y = (x - mean(x)) / sqrt(var(x) + eps) * weight + bias

Uses a single-threadgroup approach where one threadgroup processes one row,
leveraging the multi-phase reduction codegen from the @metal_jit pipeline.
"""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from kernel_compiler import metal_jit
import language as tl


@metal_jit
def _layernorm_kernel(
    x_ptr, out_ptr, weight_ptr, bias_ptr,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-row layer normalization.

    Each program processes one row of length N.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load row
    x = tl.load(x_ptr + offsets, mask=mask)

    # Compute mean
    x_sum = tl.sum(x, axis=0)
    mean = x_sum / N

    # Compute variance
    diff = x - mean
    diff_sq = diff * diff
    var_sum = tl.sum(diff_sq, axis=0)
    var = var_sum / N

    # Normalize: (x - mean) / sqrt(var + eps)
    # We approximate sqrt via the expression and use tl.exp/tl.log or direct
    # For now, compute in the store expression
    inv_std = 1.0 / tl.sqrt(var + eps)
    normed = diff * inv_std

    # Apply affine: weight * normed + bias
    w = tl.load(weight_ptr + offsets, mask=mask, other=1.0)
    b = tl.load(bias_ptr + offsets, mask=mask, other=0.0)
    out = normed * w + b

    tl.store(out_ptr + offsets, out, mask=mask)


def metal_layernorm(
    x: np.ndarray,
    weight: np.ndarray = None,
    bias: np.ndarray = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Layer Normalization on Metal GPU.

    Args:
        x: Input array, shape (..., N). Normalization is over the last axis.
        weight: Optional scale, shape (N,). Defaults to ones.
        bias: Optional shift, shape (N,). Defaults to zeros.
        eps: Epsilon for numerical stability.

    Returns:
        Normalized array, same shape as x.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    original_shape = x.shape
    N = x.shape[-1]

    if weight is None:
        weight = np.ones(N, dtype=np.float32)
    else:
        weight = np.ascontiguousarray(weight, dtype=np.float32)

    if bias is None:
        bias = np.zeros(N, dtype=np.float32)
    else:
        bias = np.ascontiguousarray(bias, dtype=np.float32)

    # Flatten to 2D: (num_rows, N)
    x_flat = x.reshape(-1, N)
    num_rows = x_flat.shape[0]
    out = np.zeros_like(x_flat)

    # Pick block size (must be >= N, power of 2)
    block = max(256, 1 << (N - 1).bit_length()) if N > 1 else 256

    # Process each row
    for row in range(num_rows):
        row_in = np.ascontiguousarray(x_flat[row])
        row_out = np.zeros(N, dtype=np.float32)
        _layernorm_kernel[(1,)](
            row_in, row_out, weight, bias,
            N, eps,
            BLOCK_SIZE=block,
        )
        out[row] = row_out

    return out.reshape(original_shape)


if __name__ == "__main__":
    print("Testing Layer Normalization on Metal...")

    # Test 1: Simple
    N = 64
    x = np.random.randn(N).astype(np.float32)
    weight = np.ones(N, dtype=np.float32)
    bias = np.zeros(N, dtype=np.float32)

    result = metal_layernorm(x, weight, bias)

    # Reference
    mean = np.mean(x)
    var = np.var(x)
    expected = (x - mean) / np.sqrt(var + 1e-5)
    print(f"1D max diff: {np.max(np.abs(result - expected)):.2e}")
    assert np.allclose(result, expected, rtol=1e-4, atol=1e-5)
    print("PASS: 1D layernorm")

    # Test 2: 2D (batch)
    x = np.random.randn(4, 128).astype(np.float32)
    result = metal_layernorm(x)
    expected = np.zeros_like(x)
    for i in range(4):
        m = np.mean(x[i])
        v = np.var(x[i])
        expected[i] = (x[i] - m) / np.sqrt(v + 1e-5)
    print(f"2D max diff: {np.max(np.abs(result - expected)):.2e}")
    assert np.allclose(result, expected, rtol=1e-3, atol=1e-4)
    print("PASS: 2D layernorm")

    # Test 3: With weight and bias
    N = 64
    x = np.random.randn(N).astype(np.float32)
    w = np.random.randn(N).astype(np.float32)
    b = np.random.randn(N).astype(np.float32)
    result = metal_layernorm(x, w, b)
    mean = np.mean(x)
    var = np.var(x)
    expected = (x - mean) / np.sqrt(var + 1e-5) * w + b
    print(f"Affine max diff: {np.max(np.abs(result - expected)):.2e}")
    assert np.allclose(result, expected, rtol=1e-3, atol=1e-4)
    print("PASS: layernorm with weight+bias")

    print("\nAll layernorm tests passed!")
