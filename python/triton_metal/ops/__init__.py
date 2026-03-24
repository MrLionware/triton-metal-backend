"""
Pre-built Metal-accelerated operations.

Usage:
    from triton_metal.ops import matmul, softmax, relu

    c = matmul(a, b)           # (M,K) @ (K,N) -> (M,N)
    s = softmax(x)             # softmax along last axis
    r = relu(x)                # element-wise ReLU
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from triton_metal.kernel_compiler import metal_jit
import triton_metal.language as tl

# ---------------------------------------------------------------------------
# Internal kernel definitions (compiled via @metal_jit)
# ---------------------------------------------------------------------------

_BLOCK_SIZE = 256


def _cdiv(a: int, b: int) -> int:
    """Ceiling division."""
    return (a + b - 1) // b


# -- Element-wise kernels ---------------------------------------------------

@metal_jit
def _relu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    out = tl.maximum(x, 0.0)
    tl.store(out_ptr + offsets, out, mask=mask)


@metal_jit
def _exp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, tl.exp(x), mask=mask)


@metal_jit
def _vector_add_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, a + b, mask=mask)


@metal_jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Single-program softmax: one threadgroup processes the entire row.

    Algorithm:
        1. Load all elements, compute max for numerical stability.
        2. Subtract max and exponentiate.
        3. Sum the exponentials.
        4. Divide each exponential by the sum.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Step 1: load and find max
    x = tl.load(x_ptr + offsets, mask=mask, other=float("-inf"))
    x_max = tl.max(x, axis=0)

    # Step 2: subtract max and exponentiate
    x_safe = tl.load(x_ptr + offsets, mask=mask, other=float("-inf"))
    numerator = tl.exp(x_safe - x_max)

    # Step 3: sum of exponentials
    denom = tl.sum(numerator, axis=0)

    # Step 4: normalise and store
    # Reload numerator for the final division (re-derive from the
    # same expression so the MSL generator places it in the correct
    # loop phase).
    x_safe2 = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    num2 = tl.exp(x_safe2 - x_max)
    result = num2 / denom
    tl.store(out_ptr + offsets, result, mask=mask)


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------

def _validate_array(arr, name: str, *, ndim: Optional[int] = None,
                    dtype=np.float32) -> np.ndarray:
    """Validate and coerce a numpy array argument.

    Parameters
    ----------
    arr : array-like
        Input to validate.
    name : str
        Argument name (for error messages).
    ndim : int or None
        If set, require exactly this number of dimensions.
    dtype : numpy dtype
        Required dtype.  If the input has a different floating dtype it will
        be cast; non-float dtypes raise an error.

    Returns
    -------
    np.ndarray
        A contiguous float32 array ready for Metal dispatch.

    Raises
    ------
    TypeError
        If *arr* is not a numpy array or cannot be converted.
    ValueError
        If the shape or dtype constraints are violated.
    """
    if not isinstance(arr, np.ndarray):
        try:
            arr = np.asarray(arr)
        except Exception:
            raise TypeError(
                f"Argument '{name}' must be a numpy array, "
                f"got {type(arr).__name__}"
            )

    if arr.size == 0:
        raise ValueError(
            f"Argument '{name}' must be non-empty (got shape {arr.shape})"
        )

    if ndim is not None and arr.ndim != ndim:
        raise ValueError(
            f"Argument '{name}' must be {ndim}-D, got {arr.ndim}-D "
            f"(shape {arr.shape})"
        )

    # Dtype coercion: accept any float, reject non-numeric.
    target_dtype = np.dtype(dtype)
    if arr.dtype != target_dtype:
        if np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(target_dtype)
        elif np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(target_dtype)
        else:
            raise ValueError(
                f"Argument '{name}' has unsupported dtype {arr.dtype}. "
                f"Expected a numeric type convertible to {target_dtype}."
            )

    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def matmul(a, b):
    """Matrix multiply ``a @ b`` on Apple Metal GPU.

    Supports ``np.ndarray`` (float32). Returns ``np.ndarray``.
    Uses hardware ``simdgroup_matrix`` 8x8 MMA.

    Parameters
    ----------
    a : np.ndarray
        Shape ``(M, K)`` float32 matrix.
    b : np.ndarray
        Shape ``(K, N)`` float32 matrix.

    Returns
    -------
    np.ndarray
        Shape ``(M, N)`` float32 result.

    Raises
    ------
    ValueError
        If inputs are not 2-D, inner dimensions mismatch, or arrays are
        empty.
    """
    a = _validate_array(a, "a", ndim=2, dtype=np.float32)
    b = _validate_array(b, "b", ndim=2, dtype=np.float32)

    if a.shape[1] != b.shape[0]:
        raise ValueError(
            f"Inner dimensions must match for matmul: "
            f"a.shape={a.shape}, b.shape={b.shape}"
        )

    # Delegate to the existing optimised simdgroup_matrix implementation.
    from triton_metal.kernels.matmul import metal_matmul
    return metal_matmul(a, b)


def softmax(x, axis: int = -1):
    """Softmax along the specified axis on Metal GPU.

    Currently supports 1-D inputs (or 2-D with ``axis=-1`` / ``axis=1``,
    computed row-by-row).

    Parameters
    ----------
    x : np.ndarray
        Input array of float32 values.
    axis : int
        Axis along which to compute softmax. Default is ``-1`` (last axis).

    Returns
    -------
    np.ndarray
        Same shape as *x*, with softmax applied.
    """
    x = _validate_array(x, "x", dtype=np.float32)

    # Normalise negative axis
    if axis < 0:
        axis = x.ndim + axis
    if axis < 0 or axis >= x.ndim:
        raise ValueError(
            f"axis {axis} is out of bounds for array with {x.ndim} dimensions"
        )

    if x.ndim == 1:
        return _softmax_1d(x)
    elif x.ndim == 2 and axis == 1:
        # Row-wise softmax: process each row independently.
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            out[i] = _softmax_1d(x[i])
        return out
    elif x.ndim == 2 and axis == 0:
        # Column-wise: transpose, apply row-wise, transpose back.
        return softmax(x.T, axis=1).T
    else:
        raise NotImplementedError(
            f"softmax is currently supported for 1-D and 2-D inputs only "
            f"(got {x.ndim}-D with axis={axis})"
        )


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    """Compute softmax on a 1-D float32 array via Metal."""
    N = x.shape[0]
    # The softmax kernel processes exactly one row per program, so the
    # BLOCK_SIZE must be >= N.  Pick the smallest power-of-two >= N, capped
    # at a reasonable maximum.
    block = max(_BLOCK_SIZE, 1 << (N - 1).bit_length()) if N > 1 else _BLOCK_SIZE
    out = np.zeros(N, dtype=np.float32)
    grid = (1,)
    _softmax_kernel[grid](x, out, N, BLOCK_SIZE=block)
    return out


def relu(x):
    """Element-wise ReLU on Metal GPU.

    Parameters
    ----------
    x : np.ndarray
        Input array (float32).

    Returns
    -------
    np.ndarray
        ``max(x, 0)`` computed on the Metal GPU, same shape as input.
    """
    x = _validate_array(x, "x", dtype=np.float32)
    flat = x.ravel()
    N = flat.shape[0]
    out = np.zeros(N, dtype=np.float32)
    grid = (_cdiv(N, _BLOCK_SIZE),)
    _relu_kernel[grid](flat, out, N, BLOCK_SIZE=_BLOCK_SIZE)
    return out.reshape(x.shape)


def exp(x):
    """Element-wise exponential on Metal GPU.

    Parameters
    ----------
    x : np.ndarray
        Input array (float32).

    Returns
    -------
    np.ndarray
        ``exp(x)`` computed on the Metal GPU, same shape as input.
    """
    x = _validate_array(x, "x", dtype=np.float32)
    flat = x.ravel()
    N = flat.shape[0]
    out = np.zeros(N, dtype=np.float32)
    grid = (_cdiv(N, _BLOCK_SIZE),)
    _exp_kernel[grid](flat, out, N, BLOCK_SIZE=_BLOCK_SIZE)
    return out.reshape(x.shape)


def vector_add(a, b):
    """Element-wise addition on Metal GPU.

    Parameters
    ----------
    a : np.ndarray
        First input array (float32).
    b : np.ndarray
        Second input array (float32), must be broadcast-compatible with *a*.

    Returns
    -------
    np.ndarray
        ``a + b`` computed on the Metal GPU.
    """
    a = _validate_array(a, "a", dtype=np.float32)
    b = _validate_array(b, "b", dtype=np.float32)

    # Handle broadcasting by expanding to a common shape first.
    try:
        common_shape = np.broadcast_shapes(a.shape, b.shape)
    except ValueError:
        raise ValueError(
            f"Shapes {a.shape} and {b.shape} are not broadcast-compatible"
        )

    a_bc = np.broadcast_to(a, common_shape).ravel().copy()
    b_bc = np.broadcast_to(b, common_shape).ravel().copy()

    N = a_bc.shape[0]
    out = np.zeros(N, dtype=np.float32)
    grid = (_cdiv(N, _BLOCK_SIZE),)
    _vector_add_kernel[grid](a_bc, b_bc, out, N, BLOCK_SIZE=_BLOCK_SIZE)
    return out.reshape(common_shape)


# ---------------------------------------------------------------------------
# Public symbols
# ---------------------------------------------------------------------------

__all__ = [
    "matmul",
    "softmax",
    "relu",
    "exp",
    "vector_add",
]
