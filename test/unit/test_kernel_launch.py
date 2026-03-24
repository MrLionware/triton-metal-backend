"""
Phase 0 Proof-of-Life Test: Hardcoded MSL Kernel Dispatch

This test verifies that we can:
1. Create a Metal device via PyObjC
2. Compile MSL source code to a Metal library
3. Create a compute pipeline state
4. Allocate Metal buffers with data
5. Dispatch a compute kernel
6. Read back and verify results

This does NOT go through the Triton compilation pipeline.
It validates the Metal runtime layer in isolation.
"""
import sys
import platform
import numpy as np
import pytest

# Skip entire module if not on macOS Apple Silicon
if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("Requires macOS on Apple Silicon", allow_module_level=True)

# Add the project to path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent.parent / "python"))

from triton_metal.metal_utils import (
    get_metal_device,
    get_device_capabilities,
    compile_metal_source,
    create_compute_pipeline,
    create_buffer,
    read_buffer,
)


# ─── MSL Kernel Sources ──────────────────────────────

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

VECTOR_MUL_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void vector_mul(
    device float* c [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        c[gid] = a[gid] * b[gid];
    }
}
"""

RELU_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void relu_kernel(
    device float* out [[buffer(0)]],
    const device float* inp [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        out[gid] = max(0.0f, inp[gid]);
    }
}
"""

SAXPY_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void saxpy(
    device float* y [[buffer(0)]],
    const device float* x [[buffer(1)]],
    constant float& a [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < N) {
        y[gid] = a * x[gid] + y[gid];
    }
}
"""

REDUCE_SUM_MSL = """
#include <metal_stdlib>
using namespace metal;

kernel void reduce_sum(
    device float* output [[buffer(0)]],
    const device float* input [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    // Simple parallel reduction within a threadgroup
    threadgroup float shared[256];
    float val = (gid < N) ? input[gid] : 0.0f;
    shared[lid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size / 2; s > 0; s >>= 1) {
        if (lid < s) {
            shared[lid] += shared[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0) {
        output[0] = shared[0];
    }
}
"""


def dispatch_kernel(device, pipeline, buffers, scalar_args, grid_size, threadgroup_size=256):
    """Helper to dispatch a Metal compute kernel."""
    import Metal
    import ctypes

    queue = device.newCommandQueue()
    cmd_buffer = queue.commandBuffer()
    encoder = cmd_buffer.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)

    # Set buffer arguments
    for idx, buf in enumerate(buffers):
        encoder.setBuffer_offset_atIndex_(buf, 0, idx)

    # Set scalar arguments as raw bytes
    import struct
    buf_offset = len(buffers)
    for idx, (value, dtype) in enumerate(scalar_args):
        if dtype == "uint":
            raw = struct.pack("<I", int(value))
        elif dtype == "float":
            raw = struct.pack("<f", float(value))
        else:
            raise ValueError(f"Unsupported scalar dtype: {dtype}")
        encoder.setBytes_length_atIndex_(raw, len(raw), buf_offset + idx)

    # Dispatch
    grid = Metal.MTLSizeMake(grid_size, 1, 1)
    tg = Metal.MTLSizeMake(min(threadgroup_size, grid_size), 1, 1)
    encoder.dispatchThreads_threadsPerThreadgroup_(grid, tg)

    encoder.endEncoding()
    cmd_buffer.commit()
    cmd_buffer.waitUntilCompleted()

    if cmd_buffer.error():
        raise RuntimeError(f"Metal command buffer error: {cmd_buffer.error()}")


class TestDeviceDiscovery:
    """Test Metal device discovery and capability querying."""

    def test_get_device(self):
        device = get_metal_device()
        assert device is not None
        assert "Apple" in device.name() or "M" in device.name()

    def test_capabilities(self):
        device = get_metal_device()
        caps = get_device_capabilities(device)
        assert caps["simd_width"] == 32
        assert caps["has_unified_memory"] is True
        assert caps["max_threadgroup_memory"] >= 16384
        assert "apple" in caps["gpu_family"]
        print(f"\nDevice: {caps['name']}")
        print(f"GPU Family: {caps['gpu_family']}")
        print(f"Max Threadgroup Size: {caps['max_threadgroup_size']}")
        print(f"Max Threadgroup Memory: {caps['max_threadgroup_memory']}")


class TestVectorAdd:
    """Test basic vector addition kernel."""

    def test_small(self):
        N = 1024
        device = get_metal_device()
        library = compile_metal_source(device, VECTOR_ADD_MSL)
        pipeline = create_compute_pipeline(device, library, "vector_add")

        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        buf_c = create_buffer(device, c.nbytes, c)
        buf_a = create_buffer(device, a.nbytes, a)
        buf_b = create_buffer(device, b.nbytes, b)

        dispatch_kernel(
            device, pipeline,
            buffers=[buf_c, buf_a, buf_b],
            scalar_args=[(N, "uint")],
            grid_size=N,
        )

        result = read_buffer(buf_c, np.float32, N)
        expected = a + b
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_large(self):
        N = 1_000_000
        device = get_metal_device()
        library = compile_metal_source(device, VECTOR_ADD_MSL)
        pipeline = create_compute_pipeline(device, library, "vector_add")

        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        buf_c = create_buffer(device, c.nbytes, c)
        buf_a = create_buffer(device, a.nbytes, a)
        buf_b = create_buffer(device, b.nbytes, b)

        dispatch_kernel(
            device, pipeline,
            buffers=[buf_c, buf_a, buf_b],
            scalar_args=[(N, "uint")],
            grid_size=N,
        )

        result = read_buffer(buf_c, np.float32, N)
        expected = a + b
        np.testing.assert_allclose(result, expected, rtol=1e-6)


class TestVectorMul:
    """Test element-wise multiplication kernel."""

    def test_basic(self):
        N = 4096
        device = get_metal_device()
        library = compile_metal_source(device, VECTOR_MUL_MSL)
        pipeline = create_compute_pipeline(device, library, "vector_mul")

        a = np.random.randn(N).astype(np.float32)
        b = np.random.randn(N).astype(np.float32)
        c = np.zeros(N, dtype=np.float32)

        buf_c = create_buffer(device, c.nbytes, c)
        buf_a = create_buffer(device, a.nbytes, a)
        buf_b = create_buffer(device, b.nbytes, b)

        dispatch_kernel(
            device, pipeline,
            buffers=[buf_c, buf_a, buf_b],
            scalar_args=[(N, "uint")],
            grid_size=N,
        )

        result = read_buffer(buf_c, np.float32, N)
        np.testing.assert_allclose(result, a * b, rtol=1e-6)


class TestRelu:
    """Test ReLU activation kernel."""

    def test_basic(self):
        N = 4096
        device = get_metal_device()
        library = compile_metal_source(device, RELU_MSL)
        pipeline = create_compute_pipeline(device, library, "relu_kernel")

        inp = np.random.randn(N).astype(np.float32)
        out = np.zeros(N, dtype=np.float32)

        buf_out = create_buffer(device, out.nbytes, out)
        buf_inp = create_buffer(device, inp.nbytes, inp)

        dispatch_kernel(
            device, pipeline,
            buffers=[buf_out, buf_inp],
            scalar_args=[(N, "uint")],
            grid_size=N,
        )

        result = read_buffer(buf_out, np.float32, N)
        np.testing.assert_allclose(result, np.maximum(0, inp), rtol=1e-6)


class TestSaxpy:
    """Test SAXPY (y = a*x + y) kernel with scalar argument."""

    def test_basic(self):
        N = 4096
        a_scalar = 2.5
        device = get_metal_device()
        library = compile_metal_source(device, SAXPY_MSL)
        pipeline = create_compute_pipeline(device, library, "saxpy")

        x = np.random.randn(N).astype(np.float32)
        y = np.random.randn(N).astype(np.float32)
        y_orig = y.copy()

        buf_y = create_buffer(device, y.nbytes, y)
        buf_x = create_buffer(device, x.nbytes, x)

        dispatch_kernel(
            device, pipeline,
            buffers=[buf_y, buf_x],
            scalar_args=[(a_scalar, "float"), (N, "uint")],
            grid_size=N,
        )

        result = read_buffer(buf_y, np.float32, N)
        expected = a_scalar * x + y_orig
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


class TestReduceSum:
    """Test parallel reduction kernel."""

    def test_small(self):
        N = 256  # Single threadgroup
        device = get_metal_device()
        library = compile_metal_source(device, REDUCE_SUM_MSL)
        pipeline = create_compute_pipeline(device, library, "reduce_sum")

        inp = np.ones(N, dtype=np.float32)  # Use ones for exact sum
        out = np.zeros(1, dtype=np.float32)

        buf_out = create_buffer(device, out.nbytes, out)
        buf_inp = create_buffer(device, inp.nbytes, inp)

        dispatch_kernel(
            device, pipeline,
            buffers=[buf_out, buf_inp],
            scalar_args=[(N, "uint")],
            grid_size=N,
            threadgroup_size=256,
        )

        result = read_buffer(buf_out, np.float32, 1)
        assert abs(result[0] - float(N)) < 1e-3, f"Expected {N}, got {result[0]}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
