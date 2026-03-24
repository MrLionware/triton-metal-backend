"""
Integration test: Vector addition through the full @metal_jit pipeline.

Tests:
- @metal_jit decorator
- Kernel tracing with tl.program_id, tl.arange, tl.load, tl.store
- Masked load/store
- MSL code generation
- Metal compilation and dispatch
- Results verification against NumPy
"""
import sys
import platform
import numpy as np
import pytest

if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("Requires macOS on Apple Silicon", allow_module_level=True)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent / "python"))

from triton_metal.kernel_compiler import metal_jit
import triton_metal.language as tl


@metal_jit
def add_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(c_ptr + offsets, a + b, mask=mask)


@metal_jit
def copy_kernel(src_ptr, dst_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(src_ptr + offsets, mask=mask)
    tl.store(dst_ptr + offsets, x, mask=mask)


@metal_jit
def mul_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(c_ptr + offsets, a * b, mask=mask)


@metal_jit
def fma_kernel(a_ptr, b_ptr, c_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """out = a * b + c"""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    c = tl.load(c_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, a * b + c, mask=mask)


def cdiv(a, b):
    return (a + b - 1) // b


class TestVectorAdd:

    def test_small_aligned(self):
        """N is a multiple of BLOCK_SIZE — no masking needed."""
        N = 1024
        BLOCK_SIZE = 256
        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        add_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(c, a + b, rtol=1e-5, atol=1e-6)

    def test_small_unaligned(self):
        """N is NOT a multiple of BLOCK_SIZE — masking required."""
        N = 1000
        BLOCK_SIZE = 256
        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        add_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(c, a + b, rtol=1e-5, atol=1e-6)

    def test_large(self):
        N = 100_000
        BLOCK_SIZE = 1024
        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        add_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(c, a + b, rtol=1e-5, atol=1e-6)

    def test_single_element(self):
        N = 1
        BLOCK_SIZE = 256
        a = np.array([3.14], dtype=np.float32)
        b = np.array([2.71], dtype=np.float32)
        c = np.zeros(1, dtype=np.float32)

        grid = (1,)
        add_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(c, a + b, rtol=1e-5)


class TestCopy:

    def test_basic(self):
        N = 4096
        BLOCK_SIZE = 256
        src = np.random.randn(N).astype(np.float32)
        dst = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        copy_kernel[grid](src, dst, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_array_equal(dst, src)


class TestMul:

    def test_basic(self):
        N = 4096
        BLOCK_SIZE = 256
        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        mul_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(c, a * b, rtol=1e-5, atol=1e-6)


class TestFMA:

    def test_basic(self):
        N = 4096
        BLOCK_SIZE = 256
        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.random.randn(N).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        fma_kernel[grid](a, b, c, out, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(out, a * b + c, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
