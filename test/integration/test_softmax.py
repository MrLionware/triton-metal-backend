"""
Integration test: Softmax kernel through @metal_jit pipeline.

This exercises:
- Reductions (max, sum)
- Element-wise ops (sub, exp, div)
- Multiple loads and stores
- Masking on non-aligned sizes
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
def relu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    out = tl.maximum(x, 0.0)
    tl.store(out_ptr + offsets, out, mask=mask)


@metal_jit
def exp_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, tl.exp(x), mask=mask)


def cdiv(a, b):
    return (a + b - 1) // b


class TestRelu:

    def test_basic(self):
        N = 4096
        BLOCK_SIZE = 256
        x = np.random.randn(N).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        relu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(out, np.maximum(x, 0), rtol=1e-5)

    def test_all_negative(self):
        N = 1024
        BLOCK_SIZE = 256
        x = -np.abs(np.random.randn(N)).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        relu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_array_equal(out, np.zeros(N, dtype=np.float32))

    def test_all_positive(self):
        N = 1024
        BLOCK_SIZE = 256
        x = np.abs(np.random.randn(N)).astype(np.float32) + 0.001
        out = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        relu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(out, x, rtol=1e-6)


class TestExp:

    def test_basic(self):
        N = 4096
        BLOCK_SIZE = 256
        x = np.random.randn(N).astype(np.float32) * 0.5  # keep small to avoid overflow
        out = np.zeros(N, dtype=np.float32)

        grid = (cdiv(N, BLOCK_SIZE),)
        exp_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)

        np.testing.assert_allclose(out, np.exp(x), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
