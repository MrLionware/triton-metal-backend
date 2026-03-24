"""Metal device management, memory allocation, and kernel dispatch.

Uses PyObjC bindings to interact with the Metal framework on macOS.
Provides MetalDriver for device discovery, MetalBufferManager for
GPU memory operations, and MetalLauncher for kernel dispatch.
"""

from __future__ import annotations

import ctypes
import platform
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# PyObjC / Metal imports – deferred so the module can be imported on non-macOS
# platforms without crashing at import time.
# ---------------------------------------------------------------------------
_METAL_AVAILABLE = False
_Metal = None  # lazily bound module reference

def _ensure_metal():
    """Import the Metal framework via PyObjC, raising on failure."""
    global _METAL_AVAILABLE, _Metal
    if _METAL_AVAILABLE:
        return _Metal

    if platform.system() != "Darwin":
        raise RuntimeError(
            "Metal is only available on macOS. "
            f"Current platform: {platform.system()}"
        )

    try:
        import Metal as _MetalModule  # type: ignore[import-untyped]
        _Metal = _MetalModule
        _METAL_AVAILABLE = True
        return _Metal
    except ImportError as exc:
        raise ImportError(
            "PyObjC Metal bindings are not installed. "
            "Install them with: pip install pyobjc-framework-Metal"
        ) from exc


# ---------------------------------------------------------------------------
# Lightweight value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPUTarget:
    """Describes the compilation target for a Metal GPU."""

    backend: str = "metal"
    arch: str = "apple-gpu"
    warp_size: int = 32
    num_warps: int = 4  # reasonable default for Apple Silicon
    extra: Dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.backend}:{self.arch}:warp{self.warp_size}"


# ---------------------------------------------------------------------------
# MetalDriver
# ---------------------------------------------------------------------------
class MetalDriver:
    """Discovers and caches the system Metal device.

    Attributes
    ----------
    _device : MTLDevice or None
        The cached default Metal device.
    _target : GPUTarget or None
        Lazily-built GPU target descriptor.
    """

    def __init__(self) -> None:
        self._device = None
        self._target: Optional[GPUTarget] = None
        self._caps: Optional[Dict[str, Any]] = None

        if self.is_active():
            self._init_device()

    # -- Device discovery ---------------------------------------------------

    def _init_device(self) -> None:
        """Create (or fetch) the default system Metal device."""
        Metal = _ensure_metal()
        device = Metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise RuntimeError(
                "MTLCreateSystemDefaultDevice() returned nil – "
                "no Metal-capable GPU found."
            )
        self._device = device

    # -- Public API ---------------------------------------------------------

    @staticmethod
    def is_active() -> bool:
        """Return True when running on macOS with Apple Silicon."""
        if platform.system() != "Darwin":
            return False
        # platform.machine() returns 'arm64' on Apple Silicon Macs.
        return platform.machine() == "arm64"

    def get_current_target(self) -> GPUTarget:
        """Return the GPUTarget for the current Metal device."""
        if self._target is not None:
            return self._target

        arch = self._detect_arch()
        self._target = GPUTarget(
            backend="metal",
            arch=arch,
            warp_size=32,
        )
        return self._target

    def get_device(self):
        """Return the cached MTLDevice instance.

        Returns
        -------
        MTLDevice
            The system default Metal device.

        Raises
        ------
        RuntimeError
            If no device has been initialised (e.g. not on macOS).
        """
        if self._device is None:
            raise RuntimeError(
                "No Metal device available. "
                "Ensure you are running on macOS with Apple Silicon."
            )
        return self._device

    # -- Properties ---------------------------------------------------------

    @property
    def device_name(self) -> str:
        """Human-readable name of the Metal device."""
        return str(self.get_device().name())

    @property
    def gpu_family(self) -> str:
        """Best-effort GPU family string (e.g. 'apple8', 'apple9')."""
        return self._detect_arch()

    @property
    def capabilities(self) -> Dict[str, Any]:
        """Dictionary of device capabilities."""
        if self._caps is not None:
            return self._caps

        device = self.get_device()
        self._caps = {
            "name": str(device.name()),
            "max_threads_per_threadgroup": device.maxThreadsPerThreadgroup(),
            "max_buffer_length": device.maxBufferLength(),
            "has_unified_memory": device.hasUnifiedMemory(),
            "recommended_max_working_set_size": (
                device.recommendedMaxWorkingSetSize()
            ),
            "max_threadgroup_memory_length": (
                device.maxThreadgroupMemoryLength()
            ),
        }
        return self._caps

    # -- Helpers ------------------------------------------------------------

    def _detect_arch(self) -> str:
        """Detect the Apple GPU architecture family.

        Uses ``supportsFamily:`` when available, falling back to a
        conservative default.
        """
        device = self.get_device()
        Metal = _ensure_metal()

        # MTLGPUFamily enum values for Apple families (PyObjC exposes them as
        # integers).  We probe from newest to oldest so we report the highest
        # supported family.
        family_map = [
            ("apple9", getattr(Metal, "MTLGPUFamilyApple9", None)),
            ("apple8", getattr(Metal, "MTLGPUFamilyApple8", None)),
            ("apple7", getattr(Metal, "MTLGPUFamilyApple7", None)),
            ("apple6", getattr(Metal, "MTLGPUFamilyApple6", None)),
            ("apple5", getattr(Metal, "MTLGPUFamilyApple5", None)),
        ]

        for name, family_enum in family_map:
            if family_enum is not None:
                try:
                    if device.supportsFamily_(family_enum):
                        return name
                except Exception:
                    # PyObjC binding may not expose supportsFamily: on older
                    # macOS versions – fall through.
                    pass

        return "apple-gpu"  # conservative fallback


# ---------------------------------------------------------------------------
# MetalBufferManager
# ---------------------------------------------------------------------------
class MetalBufferManager:
    """Manages Metal GPU buffer allocation and data transfer.

    Parameters
    ----------
    device : MTLDevice
        The Metal device used to create buffers.
    """

    def __init__(self, device) -> None:
        self._device = device
        Metal = _ensure_metal()
        # MTLResourceStorageModeShared – CPU and GPU can both access the
        # buffer.  This is the natural choice on Apple Silicon with unified
        # memory.
        self._shared_mode = Metal.MTLResourceStorageModeShared

    # -- Allocation ---------------------------------------------------------

    def allocate(self, size_bytes: int):
        """Allocate a shared-mode Metal buffer.

        Parameters
        ----------
        size_bytes : int
            Size of the buffer in bytes.  Must be > 0.

        Returns
        -------
        MTLBuffer
            A newly allocated Metal buffer.

        Raises
        ------
        ValueError
            If *size_bytes* is not positive.
        RuntimeError
            If Metal fails to create the buffer.
        """
        if size_bytes <= 0:
            raise ValueError(
                f"size_bytes must be positive, got {size_bytes}"
            )

        buf = self._device.newBufferWithLength_options_(
            size_bytes, self._shared_mode
        )
        if buf is None:
            raise RuntimeError(
                f"Metal failed to allocate buffer of {size_bytes} bytes. "
                "The device may be out of memory."
            )
        return buf

    # -- NumPy interop ------------------------------------------------------

    def from_numpy(self, array: np.ndarray):
        """Create a Metal buffer from a NumPy array, copying the data.

        Parameters
        ----------
        array : numpy.ndarray
            Source array.  Will be made contiguous if necessary.

        Returns
        -------
        MTLBuffer
            A Metal buffer containing a copy of *array*'s data.
        """
        array = np.ascontiguousarray(array)
        nbytes = array.nbytes
        if nbytes == 0:
            raise ValueError("Cannot create a Metal buffer from an empty array.")

        buf = self._device.newBufferWithBytes_length_options_(
            array.ctypes.data_as(ctypes.c_void_p),
            nbytes,
            self._shared_mode,
        )
        if buf is None:
            raise RuntimeError(
                f"Metal failed to create buffer from numpy array "
                f"({nbytes} bytes)."
            )
        return buf

    def to_numpy(
        self,
        buffer,
        dtype: np.dtype,
        shape: Union[int, Tuple[int, ...]],
    ) -> np.ndarray:
        """Read a Metal buffer back into a NumPy array.

        Parameters
        ----------
        buffer : MTLBuffer
            Source Metal buffer.
        dtype : numpy.dtype
            Element data type.
        shape : int or tuple of int
            Desired shape of the output array.

        Returns
        -------
        numpy.ndarray
            A new NumPy array with a *copy* of the buffer data.
        """
        dtype = np.dtype(dtype)
        if isinstance(shape, int):
            shape = (shape,)
        total_elements = 1
        for s in shape:
            total_elements *= s
        expected_bytes = total_elements * dtype.itemsize

        buf_length = buffer.length()
        if expected_bytes > buf_length:
            raise ValueError(
                f"Requested {expected_bytes} bytes "
                f"(shape={shape}, dtype={dtype}) but buffer only has "
                f"{buf_length} bytes."
            )

        # buffer.contents() returns a raw pointer; we wrap it with ctypes to
        # build a NumPy array, then copy so the array owns its memory.
        ptr = buffer.contents()
        if ptr is None:
            raise RuntimeError("buffer.contents() returned nil.")

        # ctypes approach: cast the void* to the appropriate c-type array.
        c_array_type = ctypes.c_uint8 * expected_bytes
        c_array = c_array_type.from_address(ptr)
        out = np.frombuffer(c_array, dtype=dtype).reshape(shape).copy()
        return out

    # -- Cleanup ------------------------------------------------------------

    @staticmethod
    def release(buffer) -> None:
        """Explicitly release a Metal buffer.

        On CPython with PyObjC the buffer will be released when its
        refcount drops to zero, so calling this is optional but can help
        free GPU memory sooner in long-running workloads.
        """
        # PyObjC objects are prevent normal release() calls; setting to None
        # drops the Python reference and lets the ObjC runtime reclaim it.
        # If callers hold their own reference the buffer stays alive until
        # all references are gone.  This is the safest approach with PyObjC.
        del buffer


# ---------------------------------------------------------------------------
# MetalLauncher
# ---------------------------------------------------------------------------
class MetalLauncher:
    """Dispatches compute kernels on a Metal device.

    Parameters
    ----------
    device : MTLDevice
        The Metal device on which kernels will execute.
    """

    def __init__(self, device) -> None:
        self._device = device
        self._queue = device.newCommandQueue()
        if self._queue is None:
            raise RuntimeError(
                "Failed to create Metal command queue. "
                "The device may have run out of resources."
            )

    # -- Synchronous launch -------------------------------------------------

    def launch(
        self,
        pipeline_state,
        buffers: Sequence[Any],
        scalar_args: Sequence[Tuple[bytes, int]] = (),
        grid: Tuple[int, int, int] = (1, 1, 1),
        threadgroup_size: Tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        """Dispatch a compute kernel and block until completion.

        Parameters
        ----------
        pipeline_state : MTLComputePipelineState
            Compiled pipeline state for the kernel.
        buffers : sequence of MTLBuffer
            Buffers to bind at sequential argument indices starting at 0.
        scalar_args : sequence of (bytes, length) tuples
            Each entry is ``(data_bytes, byte_length)`` passed via
            ``setBytes:length:atIndex:``.  Indices continue after *buffers*.
        grid : (int, int, int)
            Number of threadgroups in each dimension.
        threadgroup_size : (int, int, int)
            Threads per threadgroup in each dimension.

        Raises
        ------
        RuntimeError
            If any Metal operation fails (command buffer error, etc.).
        """
        cmd_buf = self._encode_and_dispatch(
            pipeline_state, buffers, scalar_args, grid, threadgroup_size
        )
        cmd_buf.commit()
        cmd_buf.waitUntilCompleted()

        # Check for GPU-side errors.
        error = cmd_buf.error()
        if error is not None:
            raise RuntimeError(
                f"Metal compute kernel failed: "
                f"{error.localizedDescription()}"
            )

    # -- Asynchronous launch ------------------------------------------------

    def launch_async(
        self,
        pipeline_state,
        buffers: Sequence[Any],
        scalar_args: Sequence[Tuple[bytes, int]] = (),
        grid: Tuple[int, int, int] = (1, 1, 1),
        threadgroup_size: Tuple[int, int, int] = (1, 1, 1),
    ):
        """Dispatch a compute kernel without waiting for completion.

        Returns the MTLCommandBuffer so the caller can add completion
        handlers, wait later, or chain additional work.

        Parameters
        ----------
        pipeline_state : MTLComputePipelineState
            Compiled pipeline state for the kernel.
        buffers : sequence of MTLBuffer
            Buffers to bind at sequential argument indices starting at 0.
        scalar_args : sequence of (bytes, length) tuples
            Each entry is ``(data_bytes, byte_length)``.
        grid : (int, int, int)
            Number of threadgroups in each dimension.
        threadgroup_size : (int, int, int)
            Threads per threadgroup in each dimension.

        Returns
        -------
        MTLCommandBuffer
            The committed (but not yet completed) command buffer.
        """
        cmd_buf = self._encode_and_dispatch(
            pipeline_state, buffers, scalar_args, grid, threadgroup_size
        )
        cmd_buf.commit()
        return cmd_buf

    # -- Internal encoding --------------------------------------------------

    def _encode_and_dispatch(
        self,
        pipeline_state,
        buffers: Sequence[Any],
        scalar_args: Sequence[Tuple[bytes, int]],
        grid: Tuple[int, int, int],
        threadgroup_size: Tuple[int, int, int],
    ):
        """Build a command buffer, encode the compute pass, and return it
        (uncommitted) so the caller can commit / wait as needed.
        """
        Metal = _ensure_metal()

        # -- Command buffer -------------------------------------------------
        cmd_buf = self._queue.commandBuffer()
        if cmd_buf is None:
            raise RuntimeError(
                "Failed to create Metal command buffer from command queue."
            )

        # -- Compute encoder ------------------------------------------------
        encoder = cmd_buf.computeCommandEncoder()
        if encoder is None:
            raise RuntimeError(
                "Failed to create Metal compute command encoder."
            )

        try:
            # Pipeline state
            encoder.setComputePipelineState_(pipeline_state)

            # Bind buffer arguments at sequential indices.
            for idx, buf in enumerate(buffers):
                encoder.setBuffer_offset_atIndex_(buf, 0, idx)

            # Bind scalar arguments via setBytes.  Indices continue after
            # the last buffer index.
            scalar_start = len(buffers)
            for i, (data, length) in enumerate(scalar_args):
                encoder.setBytes_length_atIndex_(
                    data, length, scalar_start + i
                )

            # -- Dispatch ---------------------------------------------------
            grid_size = Metal.MTLSizeMake(*grid)
            tg_size = Metal.MTLSizeMake(*threadgroup_size)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(
                grid_size, tg_size
            )
        finally:
            # Always end encoding – even on error – so the command buffer
            # stays in a valid state.
            encoder.endEncoding()

        return cmd_buf
