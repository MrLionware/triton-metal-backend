"""
Triton-compatible Metal driver.
"""
import platform

try:
    from triton.backends.driver import DriverBase, GPUDriver
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False
    class DriverBase:
        def __init__(self): pass

try:
    from triton.backends.compiler import GPUTarget
except ImportError:
    from ..compiler import GPUTarget


class MetalDriver(DriverBase):
    """Metal GPU driver for Triton backend discovery."""

    def __init__(self):
        super().__init__()
        self._device = None
        self._target = None

    @classmethod
    def is_active(cls) -> bool:
        return (platform.system() == "Darwin" and platform.machine() == "arm64")

    def get_current_target(self):
        if self._target is None:
            from ..metal_utils import get_metal_device, get_device_capabilities
            try:
                device = get_metal_device()
                caps = get_device_capabilities(device)
                arch = caps["gpu_family"]
            except Exception:
                arch = "apple-m2"
            self._target = GPUTarget(backend="metal", arch=arch, warp_size=32)
        return self._target

    def get_active_torch_device(self):
        import torch
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench

    def map_python_to_cpp_type(self, ty: str) -> str:
        """Map Triton type strings to C++ types for Metal."""
        mapping = {
            'i1': 'bool',
            'i8': 'int8_t',
            'i16': 'int16_t',
            'i32': 'int32_t',
            'i64': 'int64_t',
            'u8': 'uint8_t',
            'u16': 'uint16_t',
            'u32': 'uint32_t',
            'u64': 'uint64_t',
            'fp16': 'half',
            'bf16': 'bfloat',
            'fp32': 'float',
            'fp64': 'double',
        }
        # Handle pointer types
        if ty.startswith('*'):
            inner = ty[1:]
            return f"device {mapping.get(inner, inner)}*"
        return mapping.get(ty, ty)
