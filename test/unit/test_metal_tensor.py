"""
Tests for MetalTensor (persistent zero-copy GPU tensors) and MetalStream
(batched kernel dispatch).

Verifies:
- MetalTensor round-trip (from_numpy -> numpy)
- Zero-copy semantics (numpy view shares the Metal buffer's memory)
- MetalTensor.empty / MetalTensor.zeros
- MetalStream single and batched dispatch
- Batched-vs-individual dispatch overhead benchmark (25 matmuls)
"""

import sys
import platform
import struct
import time

import numpy as np
import pytest

# Skip entire module if not on macOS Apple Silicon
if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("Requires macOS on Apple Silicon", allow_module_level=True)

# Add the project to path
sys.path.insert(
    0,
    str(__import__("pathlib").Path(__file__).parent.parent.parent / "python"),
)

import Metal

from triton_metal.metal_tensor import MetalTensor
from triton_metal.metal_stream import MetalStream
from triton_metal.metal_utils import (
    get_metal_device,
    compile_metal_source,
    create_compute_pipeline,
)


# ─── MSL kernel sources used by the stream tests ─────────────────────

VECTOR_ADD_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(
    device float* c [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        c[gid] = a[gid] + b[gid];
    }
}
"""

VECTOR_SCALE_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void vector_scale(
    device float* out [[buffer(0)]],
    const device float* inp [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        out[gid] = inp[gid] * scale;
    }
}
"""


# =====================================================================
# MetalTensor tests
# =====================================================================


class TestMetalTensor:

    def test_from_numpy_roundtrip(self):
        """Data survives from_numpy -> numpy round-trip exactly."""
        a = np.random.randn(256, 256).astype(np.float32)
        t = MetalTensor.from_numpy(a)
        result = t.numpy()
        np.testing.assert_array_equal(result, a)

    def test_from_numpy_1d(self):
        """1-D arrays are handled correctly."""
        a = np.arange(100, dtype=np.float32)
        t = MetalTensor.from_numpy(a)
        assert t.shape == (100,)
        np.testing.assert_array_equal(t.numpy(), a)

    def test_from_numpy_large(self):
        """Large arrays round-trip correctly."""
        a = np.random.randn(1024, 1024).astype(np.float32)
        t = MetalTensor.from_numpy(a)
        np.testing.assert_array_equal(t.numpy(), a)

    def test_zero_copy_read(self):
        """numpy() returns a view into the Metal buffer, not a copy.

        We verify this by checking that the numpy array's underlying data
        pointer equals the Metal buffer's contents pointer.
        """
        t = MetalTensor.from_numpy(
            np.array([1.0, 2.0, 3.0], dtype=np.float32)
        )
        view = t.numpy()
        assert view[0] == 1.0
        assert view[1] == 2.0
        assert view[2] == 3.0

        # The numpy array's data pointer must match the Metal buffer's
        # shared-memory pointer — proof of zero-copy.
        np_data_ptr = view.ctypes.data
        metal_data_ptr = t.data_ptr()
        assert np_data_ptr == metal_data_ptr, (
            f"numpy data pointer ({np_data_ptr:#x}) != "
            f"Metal buffer pointer ({metal_data_ptr:#x}): NOT zero-copy!"
        )

    def test_zero_copy_no_base(self):
        """The numpy view should NOT own its data (it has a base)."""
        t = MetalTensor.from_numpy(np.zeros(16, dtype=np.float32))
        view = t.numpy()
        # np.frombuffer on a memoryview sets .base to that memoryview
        assert view.base is not None, "numpy array should be a view, not own its data"

    def test_empty(self):
        """MetalTensor.empty allocates the right shape and size."""
        t = MetalTensor.empty(64, 64, dtype=np.float32)
        assert t.shape == (64, 64)
        assert t.nbytes == 64 * 64 * 4
        assert t.numel == 64 * 64
        # Should be readable without crash
        _ = t.numpy()

    def test_zeros(self):
        """MetalTensor.zeros produces an all-zero buffer."""
        t = MetalTensor.zeros(128, dtype=np.float32)
        result = t.numpy()
        np.testing.assert_array_equal(result, np.zeros(128, dtype=np.float32))

    def test_zeros_2d(self):
        t = MetalTensor.zeros(32, 32, dtype=np.float32)
        assert t.shape == (32, 32)
        np.testing.assert_array_equal(
            t.numpy(), np.zeros((32, 32), dtype=np.float32)
        )

    def test_repr(self):
        t = MetalTensor.empty(8, 16, dtype=np.float32)
        r = repr(t)
        assert "MetalTensor" in r
        assert "(8, 16)" in r

    def test_dtype_preservation(self):
        """dtype is preserved through from_numpy."""
        for dt in [np.float32, np.int32]:
            a = np.zeros(10, dtype=dt)
            t = MetalTensor.from_numpy(a)
            assert t.dtype == np.dtype(dt)


# =====================================================================
# MetalStream tests
# =====================================================================


class TestMetalStream:

    def setup_method(self):
        """Reset the default singleton between tests."""
        MetalStream.reset_default()

    def _get_vector_add_pipeline(self, device):
        library = compile_metal_source(device, VECTOR_ADD_MSL)
        return create_compute_pipeline(device, library, "vector_add")

    def _get_vector_scale_pipeline(self, device):
        library = compile_metal_source(device, VECTOR_SCALE_MSL)
        return create_compute_pipeline(device, library, "vector_scale")

    def test_single_dispatch(self):
        """Dispatch a single vector_add kernel through MetalStream."""
        device = get_metal_device()
        pipeline = self._get_vector_add_pipeline(device)
        stream = MetalStream(device)

        N = 1024
        a = MetalTensor.from_numpy(
            np.random.randn(N).astype(np.float32), device
        )
        b = MetalTensor.from_numpy(
            np.random.randn(N).astype(np.float32), device
        )
        c = MetalTensor.zeros(N, dtype=np.float32, device=device)

        grid = (N // 256, 1, 1)
        tg = (256, 1, 1)
        stream.dispatch(pipeline, [c, a, b], [(N, "I")], grid, tg)

        count = stream.synchronize()
        assert count == 1

        expected = a.numpy() + b.numpy()
        np.testing.assert_allclose(c.numpy(), expected, rtol=1e-6)

    def test_batched_dispatch(self):
        """Multiple dispatches are batched into one command buffer."""
        device = get_metal_device()
        pipeline = self._get_vector_add_pipeline(device)
        stream = MetalStream(device)

        N = 1024
        a = MetalTensor.from_numpy(
            np.random.randn(N).astype(np.float32), device
        )
        b = MetalTensor.from_numpy(
            np.random.randn(N).astype(np.float32), device
        )
        c = MetalTensor.zeros(N, dtype=np.float32, device=device)

        grid = (N // 256, 1, 1)
        tg = (256, 1, 1)

        # Dispatch the same kernel 5 times (each reads c, writes c += a+b
        # effectively; but since vector_add writes c = a + b each time,
        # the final result should just be a + b).
        for _ in range(5):
            stream.dispatch(pipeline, [c, a, b], [(N, "I")], grid, tg)

        assert stream.pending == 5
        count = stream.synchronize()
        assert count == 5

        expected = a.numpy() + b.numpy()
        np.testing.assert_allclose(c.numpy(), expected, rtol=1e-6)

    def test_dispatch_with_metal_tensors(self):
        """MetalStream.dispatch accepts MetalTensor objects directly."""
        device = get_metal_device()
        pipeline = self._get_vector_scale_pipeline(device)
        stream = MetalStream(device)

        N = 512
        inp = MetalTensor.from_numpy(
            np.arange(N, dtype=np.float32), device
        )
        out = MetalTensor.zeros(N, dtype=np.float32, device=device)
        scale = 2.5

        grid = (N // 256 + (1 if N % 256 else 0), 1, 1)
        tg = (min(256, N), 1, 1)
        stream.dispatch(
            pipeline, [out, inp], [(scale, "f"), (N, "I")], grid, tg
        )
        stream.synchronize()

        expected = np.arange(N, dtype=np.float32) * scale
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-5)

    def test_synchronize_empty(self):
        """Synchronize with no pending dispatches returns 0."""
        stream = MetalStream()
        assert stream.synchronize() == 0

    def test_default_singleton(self):
        """MetalStream.default() returns the same instance."""
        s1 = MetalStream.default()
        s2 = MetalStream.default()
        assert s1 is s2

    def test_chained_kernels(self):
        """Two different kernels in one stream: add then scale."""
        device = get_metal_device()
        add_pipeline = self._get_vector_add_pipeline(device)
        scale_pipeline = self._get_vector_scale_pipeline(device)
        stream = MetalStream(device)

        N = 1024
        a = MetalTensor.from_numpy(
            np.random.randn(N).astype(np.float32), device
        )
        b = MetalTensor.from_numpy(
            np.random.randn(N).astype(np.float32), device
        )
        c = MetalTensor.zeros(N, dtype=np.float32, device=device)
        d = MetalTensor.zeros(N, dtype=np.float32, device=device)
        scale = 3.0

        grid = (N // 256, 1, 1)
        tg = (256, 1, 1)

        # c = a + b
        stream.dispatch(add_pipeline, [c, a, b], [(N, "I")], grid, tg)
        # d = c * scale
        stream.dispatch(
            scale_pipeline, [d, c], [(scale, "f"), (N, "I")], grid, tg
        )

        count = stream.synchronize()
        assert count == 2

        expected = (a.numpy() + b.numpy()) * scale
        np.testing.assert_allclose(d.numpy(), expected, rtol=1e-5)


# =====================================================================
# Batched matmul benchmark
# =====================================================================


# Import the tiled matmul MSL source and helpers
from triton_metal.kernels.matmul_tiled import MATMUL_TILED_F32_MSL


def _pad_to_multiple(arr, mult):
    rows, cols = arr.shape
    pad_rows = (mult - rows % mult) % mult
    pad_cols = (mult - cols % mult) % mult
    if pad_rows == 0 and pad_cols == 0:
        return arr
    return np.pad(arr, ((0, pad_rows), (0, pad_cols)), mode="constant")


class TestBatchedMatmulBenchmark:
    """Dispatch 25 tiled matmuls batched vs. individual and compare overhead."""

    NUM_MATMULS = 25
    SIZE = 256  # 256x256 matrices — small enough to run fast in CI
    BLOCK_TILE = 32

    def _setup_matmul(self, device):
        """Compile the tiled matmul pipeline and create input tensors."""
        library = compile_metal_source(device, MATMUL_TILED_F32_MSL)
        pipeline = create_compute_pipeline(
            device, library, "matmul_tiled_f32_kernel"
        )

        M = N = K = self.SIZE
        a_np = np.random.randn(M, K).astype(np.float32)
        b_np = np.random.randn(K, N).astype(np.float32)

        a_np = _pad_to_multiple(a_np, self.BLOCK_TILE)
        b_np = _pad_to_multiple(b_np, self.BLOCK_TILE)

        M_pad, K_pad = a_np.shape
        _, N_pad = b_np.shape

        a = MetalTensor.from_numpy(a_np, device)
        b = MetalTensor.from_numpy(b_np, device)
        c = MetalTensor.zeros(M_pad, N_pad, dtype=np.float32, device=device)

        # Scalar dimension buffers (the tiled kernel expects them as buffer args)
        from triton_metal.metal_utils import create_buffer

        buf_M = create_buffer(device, 4, np.array([M_pad], dtype=np.uint32))
        buf_N = create_buffer(device, 4, np.array([N_pad], dtype=np.uint32))
        buf_K = create_buffer(device, 4, np.array([K_pad], dtype=np.uint32))

        grid_x = N_pad // self.BLOCK_TILE
        grid_y = M_pad // self.BLOCK_TILE
        grid = (grid_x, grid_y, 1)
        tg = (128, 1, 1)

        return pipeline, a, b, c, buf_M, buf_N, buf_K, grid, tg, a_np, b_np

    def test_batched_matmul_correctness(self):
        """Verify that a matmul dispatched through MetalStream is correct."""
        device = get_metal_device()
        pipeline, a, b, c, buf_M, buf_N, buf_K, grid, tg, a_np, b_np = (
            self._setup_matmul(device)
        )
        stream = MetalStream(device)

        # The tiled kernel takes buffers: A(0), B(1), C(2), M(3), N(4), K(5)
        stream.dispatch(
            pipeline,
            [a.buffer, b.buffer, c.buffer, buf_M, buf_N, buf_K],
            [],  # no scalar_args — dimensions passed as buffers
            grid,
            tg,
        )
        stream.synchronize()

        expected = a_np @ b_np
        M, N = expected.shape
        result = c.numpy()[:M, :N]
        atol = self.SIZE * 1e-4
        np.testing.assert_allclose(result, expected, atol=atol, rtol=1e-4)

    def test_batched_matmul_benchmark(self):
        """25 matmuls: batched (1 sync) vs. individual (25 syncs).

        The batched path should be significantly faster due to amortised
        command-buffer overhead.
        """
        device = get_metal_device()
        pipeline, a, b, c, buf_M, buf_N, buf_K, grid, tg, _, _ = (
            self._setup_matmul(device)
        )

        buffers = [a.buffer, b.buffer, c.buffer, buf_M, buf_N, buf_K]
        n = self.NUM_MATMULS

        # --- Warmup ---
        stream = MetalStream(device)
        for _ in range(3):
            stream.dispatch(pipeline, buffers, [], grid, tg)
        stream.synchronize()

        # --- Batched: encode N dispatches, synchronize once ---
        stream_batched = MetalStream(device)
        t0 = time.perf_counter()
        for _ in range(n):
            stream_batched.dispatch(pipeline, buffers, [], grid, tg)
        stream_batched.synchronize()
        batched_ms = (time.perf_counter() - t0) * 1000

        # --- Individual: synchronize after each dispatch ---
        t0 = time.perf_counter()
        for _ in range(n):
            stream_ind = MetalStream(device)
            stream_ind.dispatch(pipeline, buffers, [], grid, tg)
            stream_ind.synchronize()
        individual_ms = (time.perf_counter() - t0) * 1000

        speedup = individual_ms / batched_ms if batched_ms > 0 else float("inf")

        print(f"\n--- Batched Matmul Benchmark ({n}x {self.SIZE}x{self.SIZE}) ---")
        print(f"  Batched  (1 sync) : {batched_ms:8.2f} ms")
        print(f"  Individual ({n} syncs): {individual_ms:8.2f} ms")
        print(f"  Speedup           : {speedup:8.2f}x")

        # We expect at least *some* speedup from batching.  Even a modest
        # 1.2x is evidence that the overhead is reduced.
        assert batched_ms < individual_ms, (
            f"Batched ({batched_ms:.2f} ms) should be faster than "
            f"individual ({individual_ms:.2f} ms)"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-s"])
