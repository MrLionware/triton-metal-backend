import torch
import numpy as np
import pytest
from triton_metal.torch_ops import matmul, softmax, relu, flash_attention, matmul_autograd


class TestTorchMatmul:
    def test_cpu_tensors(self):
        a = torch.randn(64, 128)
        b = torch.randn(128, 32)
        c = matmul(a, b)
        assert c.shape == (64, 32)
        torch.testing.assert_close(c, a @ b, rtol=1e-3, atol=1e-3)

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(),
        reason="MPS not available"
    )
    def test_mps_tensors(self):
        a = torch.randn(64, 128, device='mps')
        b = torch.randn(128, 32, device='mps')
        c = matmul(a, b)
        assert c.device.type == 'mps'
        torch.testing.assert_close(c.cpu(), (a @ b).cpu(), rtol=1e-3, atol=1e-3)

    def test_autograd(self):
        a = torch.randn(32, 64, requires_grad=True)
        b = torch.randn(64, 16, requires_grad=True)
        c = matmul_autograd(a, b)
        loss = c.sum()
        loss.backward()
        assert a.grad is not None
        assert b.grad is not None
        assert a.grad.shape == a.shape


class TestTorchSoftmax:
    def test_basic(self):
        x = torch.randn(256)
        s = softmax(x)
        assert abs(s.sum().item() - 1.0) < 1e-4


class TestTorchRelu:
    def test_basic(self):
        x = torch.randn(1024)
        r = relu(x)
        assert (r >= 0).all()


class TestTorchAttention:
    def test_basic(self):
        q = torch.randn(32, 64)
        k = torch.randn(32, 64)
        v = torch.randn(32, 64)
        out = flash_attention(q, k, v)
        assert out.shape == q.shape
