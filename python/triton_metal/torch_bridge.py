"""
PyTorch MPS <-> Metal buffer bridge.

Enables triton-metal kernels to accept torch.Tensor inputs directly,
without manual numpy conversion.
"""
import torch
import numpy as np


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert a PyTorch tensor to numpy, handling MPS device.

    For MPS tensors, this does:
    1. Move to CPU (required since MPS doesn't expose raw memory to numpy)
    2. Convert to numpy

    For CPU tensors, this is zero-copy via numpy().
    """
    if t.device.type == 'mps':
        return t.detach().cpu().numpy()
    return t.detach().numpy()


def numpy_to_tensor(arr: np.ndarray, device=None, dtype=None) -> torch.Tensor:
    """Convert numpy array back to a PyTorch tensor."""
    t = torch.from_numpy(arr)
    if dtype is not None:
        t = t.to(dtype)
    if device is not None:
        t = t.to(device)
    return t


def ensure_contiguous_numpy(t) -> tuple:
    """Convert input (tensor or numpy) to contiguous numpy array.
    Returns (numpy_array, original_device, original_dtype)."""
    if isinstance(t, torch.Tensor):
        device = t.device
        dtype = t.dtype
        return tensor_to_numpy(t.contiguous()), device, dtype
    elif isinstance(t, np.ndarray):
        return np.ascontiguousarray(t), None, None
    else:
        raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(t)}")
