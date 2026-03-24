"""
Integration tests for the triton-metal torch.compile backend.

Verifies that ``torch.compile(backend=metal_backend)`` correctly intercepts
supported operations (matmul, relu, softmax) and produces numerically correct
results, falling back to PyTorch when Metal kernels are unavailable.
"""

import platform
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Environment gate — only run on macOS Apple Silicon
# ---------------------------------------------------------------------------

if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("Requires macOS on Apple Silicon", allow_module_level=True)

# Ensure the local package tree is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "python"))

import torch  # noqa: E402
from triton_metal.torch_compile_backend import metal_backend  # noqa: E402

# Allow slightly relaxed tolerances — Metal float32 may differ from CPU at
# the ULP level, especially for reduction ops like matmul and softmax.
_RTOL = 1e-2
_ATOL = 1e-2


# ---------------------------------------------------------------------------
# Tests: basic operation replacement
# ---------------------------------------------------------------------------

class TestSimpleOps:
    """Each test compiles a tiny function and checks numerical correctness."""

    def test_simple_matmul(self):
        """Matrix multiply via the @ operator."""

        @torch.compile(backend=metal_backend)
        def fn(a, b):
            return a @ b

        a = torch.randn(64, 128)
        b = torch.randn(128, 32)
        result = fn(a, b)
        expected = a @ b
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_torch_matmul(self):
        """Explicit ``torch.matmul`` call."""

        @torch.compile(backend=metal_backend)
        def fn(a, b):
            return torch.matmul(a, b)

        a = torch.randn(32, 64)
        b = torch.randn(64, 16)
        result = fn(a, b)
        expected = torch.matmul(a, b)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_torch_mm(self):
        """``torch.mm`` (strict 2-D matrix multiply)."""

        @torch.compile(backend=metal_backend)
        def fn(a, b):
            return torch.mm(a, b)

        a = torch.randn(16, 32)
        b = torch.randn(32, 8)
        result = fn(a, b)
        expected = torch.mm(a, b)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_relu(self):
        """Element-wise ReLU."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.relu(x)

        x = torch.randn(256)
        result = fn(x)
        expected = torch.relu(x)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_relu_2d(self):
        """ReLU on a 2-D tensor."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.nn.functional.relu(x)

        x = torch.randn(32, 64)
        result = fn(x)
        expected = torch.nn.functional.relu(x)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_softmax(self):
        """Softmax along the last dimension."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.nn.functional.softmax(x, dim=-1)

        x = torch.randn(64)
        result = fn(x)
        expected = torch.nn.functional.softmax(x, dim=-1)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_softmax_2d(self):
        """Softmax on a 2-D tensor, row-wise."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.nn.functional.softmax(x, dim=1)

        x = torch.randn(8, 32)
        result = fn(x)
        expected = torch.nn.functional.softmax(x, dim=1)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)


# ---------------------------------------------------------------------------
# Tests: composed operations
# ---------------------------------------------------------------------------

class TestComposedOps:
    """Functions that combine multiple ops — verifying that the backend
    replaces each one independently and the overall graph still works."""

    def test_matmul_plus_relu(self):
        """matmul followed by relu — a common neural-net pattern."""

        @torch.compile(backend=metal_backend)
        def fn(x, w):
            return torch.relu(x @ w)

        x = torch.randn(32, 64)
        w = torch.randn(64, 16)
        result = fn(x, w)
        expected = torch.relu(x @ w)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_matmul_add_relu(self):
        """Linear layer pattern: relu(x @ w + b)."""

        @torch.compile(backend=metal_backend)
        def fn(x, w, b):
            return torch.relu(x @ w + b)

        x = torch.randn(16, 32)
        w = torch.randn(32, 8)
        b = torch.randn(8)
        result = fn(x, w, b)
        expected = torch.relu(x @ w + b)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_matmul_softmax(self):
        """matmul followed by softmax — attention-like pattern."""

        @torch.compile(backend=metal_backend)
        def fn(q, k):
            scores = q @ k.T
            return torch.nn.functional.softmax(scores, dim=-1)

        q = torch.randn(8, 16)
        k = torch.randn(8, 16)
        result = fn(q, k)
        expected = torch.nn.functional.softmax(q @ k.T, dim=-1)
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)

    def test_multiple_matmuls(self):
        """Two matmuls in sequence — two-layer pattern."""

        @torch.compile(backend=metal_backend)
        def fn(x, w1, w2):
            h = torch.relu(x @ w1)
            return h @ w2

        x = torch.randn(16, 32)
        w1 = torch.randn(32, 64)
        w2 = torch.randn(64, 8)
        result = fn(x, w1, w2)
        expected = torch.relu(x @ w1) @ w2
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)


# ---------------------------------------------------------------------------
# Tests: output properties
# ---------------------------------------------------------------------------

class TestOutputProperties:
    """Verify that outputs have the right shapes, dtypes, etc."""

    def test_output_shape(self):
        @torch.compile(backend=metal_backend)
        def fn(a, b):
            return a @ b

        a = torch.randn(10, 20)
        b = torch.randn(20, 30)
        result = fn(a, b)
        assert result.shape == (10, 30)

    def test_output_dtype(self):
        @torch.compile(backend=metal_backend)
        def fn(a, b):
            return a @ b

        a = torch.randn(8, 8)
        b = torch.randn(8, 8)
        result = fn(a, b)
        assert result.dtype == torch.float32

    def test_relu_non_negative(self):
        """All relu outputs must be >= 0."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.relu(x)

        x = torch.randn(1024)
        result = fn(x)
        assert (result >= 0).all()

    def test_softmax_sums_to_one(self):
        """Softmax output should sum to ~1 along the reduction dim."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.nn.functional.softmax(x, dim=-1)

        x = torch.randn(32)
        result = fn(x)
        assert abs(result.sum().item() - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# Tests: named backend registration
# ---------------------------------------------------------------------------

class TestNamedBackend:
    """Verify the backend is registered under the name 'triton-metal'."""

    def test_named_backend_relu(self):
        """Compile using the string name instead of the function object."""

        @torch.compile(backend="triton-metal")
        def fn(x):
            return torch.relu(x)

        x = torch.randn(256)
        result = fn(x)
        assert (result >= 0).all()

    def test_named_backend_matmul(self):
        @torch.compile(backend="triton-metal")
        def fn(a, b):
            return a @ b

        a = torch.randn(16, 32)
        b = torch.randn(32, 8)
        result = fn(a, b)
        expected = a @ b
        torch.testing.assert_close(result, expected, rtol=_RTOL, atol=_ATOL)


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Boundary conditions and potential failure modes."""

    def test_small_matmul(self):
        """1x1 scalar matmul."""

        @torch.compile(backend=metal_backend)
        def fn(a, b):
            return a @ b

        a = torch.tensor([[3.0]])
        b = torch.tensor([[7.0]])
        result = fn(a, b)
        torch.testing.assert_close(result, torch.tensor([[21.0]]), rtol=1e-5, atol=1e-5)

    def test_empty_relu(self):
        """ReLU on a zero-element tensor should return the same shape."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.relu(x)

        x = torch.randn(0)
        result = fn(x)
        assert result.shape == (0,)

    def test_passthrough_unsupported_op(self):
        """Ops we don't support should still work (handled by PyTorch)."""

        @torch.compile(backend=metal_backend)
        def fn(x):
            return torch.sin(x) + torch.cos(x)

        x = torch.randn(64)
        result = fn(x)
        expected = torch.sin(x) + torch.cos(x)
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s", "--tb=short"])
