"""
MetalTensor: Persistent GPU tensor with zero-copy CPU access.

The key to eliminating dispatch overhead is keeping data on the GPU
between operations. MetalTensor wraps an MTLBuffer in StorageModeShared
(unified memory), meaning:
- GPU reads/writes directly to this memory
- CPU can read the same memory without copying (via .numpy())
- No per-call buffer creation or data transfer needed

Usage:
    a = MetalTensor.from_numpy(np.random.randn(1024, 1024).astype(np.float32))
    b = MetalTensor.from_numpy(np.random.randn(1024, 1024).astype(np.float32))
    c = MetalTensor.empty(1024, 1024)

    # Dispatch kernel using persistent buffers (no copy)
    stream.enqueue(matmul_pipeline, [c, a, b], grid, tg_size)
    stream.synchronize()

    result = c.numpy()  # Zero-copy: wraps the same memory as numpy array
"""

import ctypes

import numpy as np

import Metal


class MetalTensor:
    """A tensor backed by a persistent MTLBuffer in StorageModeShared.

    The underlying buffer lives in Apple's unified memory, so both the CPU
    and GPU can access it directly without explicit transfers.  The
    :meth:`numpy` method returns a NumPy array that *views* the same memory
    (zero-copy).
    """

    def __init__(self, buffer, shape, dtype, device=None):
        """Wrap an existing MTLBuffer as a MetalTensor.

        Args:
            buffer: An ``MTLBuffer`` (``StorageModeShared``).
            shape: Tuple of ints describing the tensor dimensions.
            dtype: NumPy dtype of the elements.
            device: Optional ``MTLDevice``; defaults to the system default.
        """
        self.buffer = buffer  # MTLBuffer (persistent, StorageModeShared)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self._device = device or Metal.MTLCreateSystemDefaultDevice()

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @staticmethod
    def from_numpy(arr, device=None):
        """Create a MetalTensor from a numpy array.

        Performs a single copy of the data into a new shared-memory Metal
        buffer.  Subsequent reads via :meth:`numpy` are zero-copy.

        Args:
            arr: A NumPy array (will be made C-contiguous if necessary).
            device: Optional ``MTLDevice``.

        Returns:
            MetalTensor backed by a new ``MTLBuffer``.
        """
        arr = np.ascontiguousarray(arr)
        device = device or Metal.MTLCreateSystemDefaultDevice()
        buf = device.newBufferWithBytes_length_options_(
            arr.tobytes(), arr.nbytes, Metal.MTLResourceStorageModeShared
        )
        if buf is None:
            raise RuntimeError(
                f"Failed to create Metal buffer of {arr.nbytes} bytes."
            )
        return MetalTensor(buf, arr.shape, arr.dtype, device)

    @staticmethod
    def empty(*shape, dtype=np.float32, device=None):
        """Allocate an uninitialised MetalTensor (no data copy).

        Args:
            *shape: Dimension sizes.
            dtype: NumPy dtype (default ``float32``).
            device: Optional ``MTLDevice``.

        Returns:
            MetalTensor with uninitialised contents.
        """
        device = device or Metal.MTLCreateSystemDefaultDevice()
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        buf = device.newBufferWithLength_options_(
            nbytes, Metal.MTLResourceStorageModeShared
        )
        if buf is None:
            raise RuntimeError(
                f"Failed to create Metal buffer of {nbytes} bytes."
            )
        return MetalTensor(buf, shape, dtype, device)

    @staticmethod
    def zeros(*shape, dtype=np.float32, device=None):
        """Allocate a zero-initialised MetalTensor.

        Args:
            *shape: Dimension sizes.
            dtype: NumPy dtype (default ``float32``).
            device: Optional ``MTLDevice``.

        Returns:
            MetalTensor filled with zeros.
        """
        t = MetalTensor.empty(*shape, dtype=dtype, device=device)
        # Zero the buffer via ctypes memset on the shared-memory region.
        # buffer.contents() returns an objc.varlist; we obtain a memoryview
        # via .as_buffer() and then get a ctypes-addressable object from it.
        mv = t.buffer.contents().as_buffer(t.nbytes)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mv))
        ctypes.memset(addr, 0, t.nbytes)
        return t

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def numpy(self):
        """Return a NumPy array that *views* the Metal buffer memory.

        This is truly zero-copy: ``buffer.contents().as_buffer(nbytes)``
        returns a ``memoryview`` of the shared memory, and
        ``np.frombuffer`` on a ``memoryview`` creates a view (no copy).

        Returns:
            numpy.ndarray: A view into the Metal buffer's shared memory.
        """
        contents = self.buffer.contents()
        mv = contents.as_buffer(self.nbytes)
        return np.frombuffer(mv, dtype=self.dtype).reshape(self.shape)

    def data_ptr(self):
        """Return the raw pointer (int) to the buffer's shared memory.

        Useful for verifying zero-copy semantics: the numpy array's
        ``ctypes.data`` should equal this value.
        """
        mv = self.buffer.contents().as_buffer(self.nbytes)
        return ctypes.addressof(ctypes.c_char.from_buffer(mv))

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def nbytes(self):
        """Total size of the tensor data in bytes."""
        return int(np.prod(self.shape)) * self.dtype.itemsize

    @property
    def numel(self):
        """Total number of elements in the tensor."""
        return int(np.prod(self.shape))

    @property
    def device(self):
        """The ``MTLDevice`` this tensor's buffer was allocated on."""
        return self._device

    # ------------------------------------------------------------------
    # Dunder methods
    # ------------------------------------------------------------------

    def __repr__(self):
        return f"MetalTensor(shape={self.shape}, dtype={self.dtype})"

    def __len__(self):
        if len(self.shape) == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]
