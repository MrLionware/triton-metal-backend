"""
Integration test: Reduction operations and softmax through @metal_jit.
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


def cdiv(a, b):
    return (a + b - 1) // b


@metal_jit
def sum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr + pid, s)


@metal_jit
def max_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask, other=-float('inf'))
    m = tl.max(x, axis=0)
    tl.store(out_ptr + pid, m)


@metal_jit
def softmax_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, axis=0)
    softmax_out = exp_x / sum_exp
    tl.store(out_ptr + offsets, softmax_out, mask=mask)


class TestReduceSum:

    def test_ones(self):
        N = 256
        x = np.ones(N, dtype=np.float32)
        out = np.zeros(1, dtype=np.float32)
        sum_kernel[(1,)](x, out, N, BLOCK_SIZE=256)
        assert abs(out[0] - N) < 0.1

    def test_random(self):
        N = 512
        x = np.random.randn(N).astype(np.float32)
        out = np.zeros(1, dtype=np.float32)
        sum_kernel[(1,)](x, out, N, BLOCK_SIZE=512)
        np.testing.assert_allclose(out[0], np.sum(x), rtol=1e-4)


class TestReduceMax:

    def test_basic(self):
        N = 256
        x = np.random.randn(N).astype(np.float32)
        out = np.zeros(1, dtype=np.float32)
        max_kernel[(1,)](x, out, N, BLOCK_SIZE=256)
        np.testing.assert_allclose(out[0], np.max(x), rtol=1e-5)

    def test_with_known_max(self):
        N = 256
        x = np.zeros(N, dtype=np.float32)
        x[100] = 42.0
        out = np.zeros(1, dtype=np.float32)
        max_kernel[(1,)](x, out, N, BLOCK_SIZE=256)
        assert abs(out[0] - 42.0) < 1e-5


class TestSoftmax:

    def test_small(self):
        N = 64
        x = np.random.randn(N).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)
        softmax_kernel[(1,)](x, out, N, BLOCK_SIZE=64)
        expected = np.exp(x - np.max(x)) / np.sum(np.exp(x - np.max(x)))
        np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-6)

    def test_medium(self):
        N = 256
        x = np.random.randn(N).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)
        softmax_kernel[(1,)](x, out, N, BLOCK_SIZE=256)
        expected = np.exp(x - np.max(x)) / np.sum(np.exp(x - np.max(x)))
        np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-6)

    def test_sums_to_one(self):
        N = 128
        x = np.random.randn(N).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)
        softmax_kernel[(1,)](x, out, N, BLOCK_SIZE=128)
        assert abs(np.sum(out) - 1.0) < 1e-5

    def test_all_equal(self):
        """Softmax of equal values should be uniform."""
        N = 64
        x = np.full(N, 3.0, dtype=np.float32)
        out = np.zeros(N, dtype=np.float32)
        softmax_kernel[(1,)](x, out, N, BLOCK_SIZE=64)
        expected = np.full(N, 1.0 / N, dtype=np.float32)
        np.testing.assert_allclose(out, expected, rtol=1e-4)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
