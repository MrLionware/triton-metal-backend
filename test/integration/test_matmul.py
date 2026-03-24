"""
Integration test: Tiled matrix multiplication using simdgroup_matrix on Metal.

This exercises:
- simdgroup_matrix<float, 8, 8> hardware MMA on Apple Silicon
- Tiled dispatch (one SIMD-group per 8x8 output tile)
- Padding for non-multiple-of-8 dimensions
- Correctness against np.matmul across various sizes
- GFLOPS measurement for a larger workload
"""
import sys
import platform
import time
import numpy as np
import pytest

if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("Requires macOS on Apple Silicon", allow_module_level=True)

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent.parent.parent / "python")
)

from triton_metal.kernels.matmul import metal_matmul


class TestMatmulSmall:
    """8x8 -- exactly one SIMD-group tile, no padding needed."""

    def test_identity(self):
        """A @ I == A."""
        a = np.random.randn(8, 8).astype(np.float32)
        b = np.eye(8, dtype=np.float32)
        result = metal_matmul(a, b)
        np.testing.assert_allclose(result, a, rtol=1e-5, atol=1e-6)

    def test_random(self):
        a = np.random.randn(8, 8).astype(np.float32)
        b = np.random.randn(8, 8).astype(np.float32)
        result = metal_matmul(a, b)
        expected = np.matmul(a, b)
        np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)


class TestMatmulMedium:
    """64x64 -- multiple tiles, still powers-of-two."""

    def test_square_64(self):
        a = np.random.randn(64, 64).astype(np.float32)
        b = np.random.randn(64, 64).astype(np.float32)
        result = metal_matmul(a, b)
        expected = np.matmul(a, b)
        np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)


class TestMatmulRectangular:
    """Non-square matrices: 32x64 @ 64x16."""

    def test_rect(self):
        M, K, N = 32, 64, 16
        a = np.random.randn(M, K).astype(np.float32)
        b = np.random.randn(K, N).astype(np.float32)
        result = metal_matmul(a, b)
        expected = np.matmul(a, b)
        assert result.shape == (M, N)
        np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)


class TestMatmulLarge:
    """256x256 -- larger workload, also used for GFLOPS measurement."""

    def test_square_256(self):
        M = K = N = 256
        a = np.random.randn(M, K).astype(np.float32)
        b = np.random.randn(K, N).astype(np.float32)
        result = metal_matmul(a, b)
        expected = np.matmul(a, b)
        np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)

    def test_gflops(self):
        """Measure throughput for 256x256 matmul and print GFLOPS."""
        M = K = N = 256
        a = np.random.randn(M, K).astype(np.float32)
        b = np.random.randn(K, N).astype(np.float32)

        # Warm-up
        metal_matmul(a, b)

        n_iters = 20
        start = time.perf_counter()
        for _ in range(n_iters):
            metal_matmul(a, b)
        elapsed = time.perf_counter() - start

        flops_per_matmul = 2 * M * N * K  # multiply-add = 2 ops per element
        total_flops = flops_per_matmul * n_iters
        gflops = total_flops / elapsed / 1e9
        avg_ms = elapsed / n_iters * 1000

        print(f"\n  Metal simdgroup_matrix matmul {M}x{K} @ {K}x{N}")
        print(f"  {avg_ms:.3f} ms / iter   ({gflops:.2f} GFLOPS)")


class TestMatmulNonAligned:
    """Dimensions that are NOT multiples of 8 -- exercises padding logic."""

    def test_100x100(self):
        M = K = N = 100
        a = np.random.randn(M, K).astype(np.float32)
        b = np.random.randn(K, N).astype(np.float32)
        result = metal_matmul(a, b)
        expected = np.matmul(a, b)
        assert result.shape == (M, N)
        np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)

    def test_13x7_times_7x11(self):
        """Odd small sizes that require padding on every dimension."""
        M, K, N = 13, 7, 11
        a = np.random.randn(M, K).astype(np.float32)
        b = np.random.randn(K, N).astype(np.float32)
        result = metal_matmul(a, b)
        expected = np.matmul(a, b)
        assert result.shape == (M, N)
        np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-4)

    def test_1x1(self):
        """Degenerate 1x1 matmul (scalar product)."""
        a = np.array([[3.0]], dtype=np.float32)
        b = np.array([[7.0]], dtype=np.float32)
        result = metal_matmul(a, b)
        np.testing.assert_allclose(result, [[21.0]], rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
