"""Triton compiler backend for Apple Silicon GPUs via Metal."""

__version__ = "0.1.0"

try:
    from .backend import MetalBackend
    from .driver import MetalDriver
except ImportError:
    # triton may not be installed yet (e.g. during package resolution).
    MetalBackend = None
    MetalDriver = None

__all__ = ["MetalBackend", "MetalDriver", "__version__"]
