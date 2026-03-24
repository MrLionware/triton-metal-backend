"""Metal device discovery and capability utilities.

Provides Python functions for interacting with Apple Metal devices via PyObjC,
including device discovery, capability querying, shader compilation, pipeline
creation, and buffer management.
"""

import ctypes

import numpy as np

import Metal  # PyObjC Metal framework bindings


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------


def get_metal_device():
    """Return the default Metal device (MTLDevice).

    Uses ``Metal.MTLCreateSystemDefaultDevice()`` to obtain the system default
    GPU.

    Returns:
        MTLDevice: The default Metal device object.

    Raises:
        RuntimeError: If no Metal-capable device is available on this system.
    """
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        raise RuntimeError(
            "No Metal device found. Ensure you are running on Apple Silicon "
            "or a Mac with a Metal-capable GPU."
        )
    return device


# ---------------------------------------------------------------------------
# GPU family detection
# ---------------------------------------------------------------------------

# Mapping from MTLGPUFamily enum values to human-readable identifiers.
# Listed in *descending* order so the first match is the highest family.
_GPU_FAMILY_MAP = [
    (Metal.MTLGPUFamilyApple9, "apple-m3"),
    (Metal.MTLGPUFamilyApple8, "apple-m2"),
    (Metal.MTLGPUFamilyApple7, "apple-m1"),
]


def get_gpu_family(device) -> str:
    """Determine the highest GPU family supported by *device*.

    Checks ``device.supportsFamily_()`` against known ``MTLGPUFamily`` values
    and returns a human-readable string such as ``"apple-m1"``, ``"apple-m2"``,
    or ``"apple-m3"`` (which also covers M4).

    Args:
        device: An ``MTLDevice`` instance (e.g. from :func:`get_metal_device`).

    Returns:
        str: The highest supported GPU family identifier.

    Raises:
        RuntimeError: If the device does not match any known Apple Silicon GPU
            family.
    """
    for family_enum, family_name in _GPU_FAMILY_MAP:
        if device.supportsFamily_(family_enum):
            return family_name

    raise RuntimeError(
        f"Unable to determine GPU family for device '{device.name()}'. "
        "The device may predate Apple Silicon or use an unsupported GPU."
    )


# ---------------------------------------------------------------------------
# Capability querying
# ---------------------------------------------------------------------------


def get_device_capabilities(device) -> dict:
    """Return a dictionary of Metal device capabilities.

    Args:
        device: An ``MTLDevice`` instance.

    Returns:
        dict: A mapping with the following keys:

        - **name** (*str*) -- Human-readable device name.
        - **gpu_family** (*str*) -- Result of :func:`get_gpu_family`.
        - **max_threadgroup_size** -- ``MTLSize`` from
          ``device.maxThreadsPerThreadgroup()``.
        - **max_threadgroup_memory** (*int*) -- Maximum threadgroup memory in
          bytes.
        - **max_buffer_length** (*int*) -- Maximum single-buffer length in
          bytes.
        - **simd_width** (*int*) -- SIMD lane width (32 for all current Apple
          Silicon).
        - **has_unified_memory** (*bool*) -- Whether the device uses a unified
          memory architecture.
        - **recommended_max_working_set_size** (*int*) -- Recommended upper
          bound on GPU memory usage in bytes.
    """
    return {
        "name": device.name(),
        "gpu_family": get_gpu_family(device),
        "max_threadgroup_size": device.maxThreadsPerThreadgroup(),
        "max_threadgroup_memory": device.maxThreadgroupMemoryLength(),
        "max_buffer_length": device.maxBufferLength(),
        "simd_width": 32,  # All current Apple Silicon GPUs use 32-wide SIMD.
        "has_unified_memory": device.hasUnifiedMemory(),
        "recommended_max_working_set_size": device.recommendedMaxWorkingSetSize(),
    }


# ---------------------------------------------------------------------------
# Shader compilation
# ---------------------------------------------------------------------------


def compile_metal_source(device, source: str):
    """Compile a Metal Shading Language (MSL) source string into an MTLLibrary.

    Args:
        device: An ``MTLDevice`` instance.
        source (str): MSL source code.

    Returns:
        MTLLibrary: The compiled Metal library.

    Raises:
        RuntimeError: If compilation fails (includes compiler diagnostics in
            the error message).
    """
    options = Metal.MTLCompileOptions.alloc().init()
    library, error = device.newLibraryWithSource_options_error_(
        source, options, None
    )
    if library is None:
        error_msg = str(error) if error is not None else "unknown error"
        raise RuntimeError(f"Metal shader compilation failed: {error_msg}")
    return library


# ---------------------------------------------------------------------------
# Compute pipeline creation
# ---------------------------------------------------------------------------


def create_compute_pipeline(device, library, function_name: str):
    """Create a compute pipeline state for a named kernel function.

    Args:
        device: An ``MTLDevice`` instance.
        library: An ``MTLLibrary`` (e.g. from :func:`compile_metal_source`).
        function_name (str): The name of the kernel function inside *library*.

    Returns:
        MTLComputePipelineState: The compiled pipeline state object.

    Raises:
        RuntimeError: If the function cannot be found in the library or
            pipeline creation fails.
    """
    function = library.newFunctionWithName_(function_name)
    if function is None:
        raise RuntimeError(
            f"Function '{function_name}' not found in the Metal library."
        )

    pipeline_state, error = device.newComputePipelineStateWithFunction_error_(
        function, None
    )
    if pipeline_state is None:
        error_msg = str(error) if error is not None else "unknown error"
        raise RuntimeError(
            f"Failed to create compute pipeline state for "
            f"'{function_name}': {error_msg}"
        )
    return pipeline_state


# ---------------------------------------------------------------------------
# Buffer management
# ---------------------------------------------------------------------------


def create_buffer(device, size_bytes: int, data=None):
    """Create a Metal buffer, optionally initialised from a NumPy array.

    The buffer is always created with ``MTLResourceStorageModeShared`` so that
    both CPU and GPU can access the contents directly (unified memory).

    Args:
        device: An ``MTLDevice`` instance.
        size_bytes (int): The size of the buffer in bytes.
        data: Optional NumPy array whose raw bytes will be copied into the
            buffer.  When provided, *size_bytes* is still respected (it should
            match ``data.nbytes``).

    Returns:
        MTLBuffer: The newly created Metal buffer.

    Raises:
        RuntimeError: If buffer allocation fails.
    """
    options = Metal.MTLResourceStorageModeShared

    if data is not None:
        # Ensure we have a contiguous C-order array and pass raw bytes.
        data = np.ascontiguousarray(data)
        buffer = device.newBufferWithBytes_length_options_(
            data.tobytes(),
            size_bytes,
            options,
        )
    else:
        buffer = device.newBufferWithLength_options_(size_bytes, options)

    if buffer is None:
        raise RuntimeError(
            f"Failed to create Metal buffer of {size_bytes} bytes."
        )
    return buffer


def read_buffer(buffer, dtype, count: int) -> np.ndarray:
    """Read the contents of a Metal buffer into a NumPy array.

    Args:
        buffer: An ``MTLBuffer`` whose contents will be read.
        dtype: A NumPy dtype (e.g. ``np.float32``) describing the element
            type.
        count (int): The number of elements to read.

    Returns:
        numpy.ndarray: A 1-D array of shape ``(count,)`` with the specified
        dtype, containing a *copy* of the buffer data.
    """
    contents = buffer.contents()
    total_bytes = np.dtype(dtype).itemsize * count
    mv = contents.as_buffer(total_bytes)
    return np.frombuffer(mv, dtype=dtype, count=count).copy()
