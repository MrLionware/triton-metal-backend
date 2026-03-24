"""
PyTorch-compatible ops powered by triton-metal.

Usage:
    import torch
    from triton_metal.torch_ops import matmul, softmax, flash_attention, relu, layernorm

    a = torch.randn(256, 256, device='mps')
    b = torch.randn(256, 256, device='mps')
    c = matmul(a, b)  # Returns MPS tensor
"""
import torch
import numpy as np
from .torch_bridge import ensure_contiguous_numpy, numpy_to_tensor


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Matrix multiply using Metal GPU via triton-metal.

    Accepts CPU or MPS tensors, returns tensor on the same device.
    Uses the tiled matmul kernel (1098 GFLOPS peak).
    """
    a_np, device_a, dtype_a = ensure_contiguous_numpy(a.float())
    b_np, device_b, dtype_b = ensure_contiguous_numpy(b.float())

    from .kernels.matmul_tiled import metal_matmul_tiled
    result_np = metal_matmul_tiled(a_np, b_np)

    device = device_a or device_b or torch.device('cpu')
    return numpy_to_tensor(result_np, device=device, dtype=dtype_a)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax using Metal GPU."""
    x_np, device, dtype = ensure_contiguous_numpy(x.float())
    from .ops import softmax as metal_softmax
    result_np = metal_softmax(x_np, axis=dim)
    return numpy_to_tensor(result_np, device=device, dtype=dtype)


def relu(x: torch.Tensor) -> torch.Tensor:
    """ReLU using Metal GPU."""
    x_np, device, dtype = ensure_contiguous_numpy(x.float())
    from .ops import relu as metal_relu
    result_np = metal_relu(x_np)
    return numpy_to_tensor(result_np, device=device, dtype=dtype)


def flash_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    causal: bool = False
) -> torch.Tensor:
    """Flash Attention using Metal GPU.

    Args:
        q, k, v: (N, d) or (B, N, d) tensors
        causal: Apply causal masking
    Returns:
        Output tensor, same shape as q
    """
    q_np, device, dtype = ensure_contiguous_numpy(q.float())
    k_np, _, _ = ensure_contiguous_numpy(k.float())
    v_np, _, _ = ensure_contiguous_numpy(v.float())
    from .kernels.attention import metal_flash_attention
    result_np = metal_flash_attention(q_np, k_np, v_np, causal=causal)
    return numpy_to_tensor(result_np, device=device, dtype=dtype)


def layernorm(
    x: torch.Tensor,
    weight: torch.Tensor = None,
    bias: torch.Tensor = None,
    eps: float = 1e-5
) -> torch.Tensor:
    """Layer Normalization using Metal GPU."""
    x_np, device, dtype = ensure_contiguous_numpy(x.float())
    w_np = ensure_contiguous_numpy(weight.float())[0] if weight is not None else None
    b_np = ensure_contiguous_numpy(bias.float())[0] if bias is not None else None
    from .kernels.layernorm import metal_layernorm
    result_np = metal_layernorm(x_np, w_np, b_np, eps=eps)
    return numpy_to_tensor(result_np, device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Autograd support
# ---------------------------------------------------------------------------

class MetalMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        grad_a = matmul(grad_output, b.t()) if ctx.needs_input_grad[0] else None
        grad_b = matmul(a.t(), grad_output) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b


# Expose autograd-enabled versions
def matmul_autograd(a, b):
    """Matrix multiply with autograd support for backpropagation."""
    return MetalMatmul.apply(a, b)
