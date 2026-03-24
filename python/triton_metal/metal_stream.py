"""
MetalStream: Batched kernel dispatch for minimal overhead.

Instead of creating a new command buffer for each kernel (2ms overhead),
MetalStream accumulates multiple dispatches and flushes them in a single
command buffer commit. This eliminates per-call GPU synchronization.

Usage:
    stream = MetalStream.default()

    # These just encode into the current command buffer (microseconds each)
    stream.dispatch(matmul_pipeline, [c, a, b], scalars, grid, tg)
    stream.dispatch(relu_pipeline, [out, c], scalars, grid2, tg2)
    stream.dispatch(softmax_pipeline, [result, out], scalars, grid3, tg3)

    # This commits and waits (one GPU round-trip for all 3 kernels)
    stream.synchronize()
"""

import struct

import Metal


class MetalStream:
    """A command-buffer batcher that encodes multiple kernel dispatches and
    flushes them in a single ``commit`` + ``waitUntilCompleted`` round-trip.

    Encoding a dispatch is very fast (~10--50 us) because it only appends
    to the in-flight command buffer.  The expensive GPU round-trip happens
    only when :meth:`synchronize` is called.
    """

    _default = None

    def __init__(self, device=None):
        """Create a new MetalStream.

        Args:
            device: Optional ``MTLDevice``.  Defaults to the system default.
        """
        self.device = device or Metal.MTLCreateSystemDefaultDevice()
        self.queue = self.device.newCommandQueue()
        self._cmd_buffer = None
        self._encoder = None
        self._dispatch_count = 0

    @classmethod
    def default(cls, device=None):
        """Return (and lazily create) the singleton default stream.

        Args:
            device: Optional ``MTLDevice`` used only on first creation.

        Returns:
            MetalStream: The shared default stream instance.
        """
        if cls._default is None:
            cls._default = cls(device)
        return cls._default

    @classmethod
    def reset_default(cls):
        """Discard the singleton default stream (useful in tests)."""
        cls._default = None

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def dispatch(self, pipeline_state, buffers, scalar_args, grid, threadgroup_size):
        """Encode a compute kernel dispatch into the current command buffer.

        This is *fast* (~10--50 us) because it only encodes into the
        command buffer without submitting to the GPU.

        Args:
            pipeline_state: ``MTLComputePipelineState`` for the kernel.
            buffers: List of ``MTLBuffer`` objects (or ``MetalTensor``
                instances, in which case ``.buffer`` is used
                automatically).
            scalar_args: List of ``(value, format_char)`` pairs.  Each
                *format_char* is a :mod:`struct` format character
                (e.g. ``'I'`` for uint32, ``'f'`` for float32).
            grid: ``(x, y, z)`` threadgroup grid dimensions.
            threadgroup_size: ``(x, y, z)`` threads per threadgroup.
        """
        if self._encoder is None:
            self._cmd_buffer = self.queue.commandBuffer()
            self._encoder = self._cmd_buffer.computeCommandEncoder()

        self._encoder.setComputePipelineState_(pipeline_state)

        # Set buffer arguments -----------------------------------------
        for idx, buf in enumerate(buffers):
            if hasattr(buf, "buffer"):  # MetalTensor
                self._encoder.setBuffer_offset_atIndex_(buf.buffer, 0, idx)
            else:  # raw MTLBuffer
                self._encoder.setBuffer_offset_atIndex_(buf, 0, idx)

        # Set scalar arguments -----------------------------------------
        buf_offset = len(buffers)
        for idx, (value, fmt) in enumerate(scalar_args):
            raw = struct.pack(f"<{fmt}", value)
            self._encoder.setBytes_length_atIndex_(raw, len(raw), buf_offset + idx)

        # Dispatch -----------------------------------------------------
        grid_mtl = Metal.MTLSizeMake(*grid)
        tg_mtl = Metal.MTLSizeMake(*threadgroup_size)
        self._encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid_mtl, tg_mtl)

        self._dispatch_count += 1

    # ------------------------------------------------------------------
    # Synchronisation
    # ------------------------------------------------------------------

    def synchronize(self):
        """Commit all pending dispatches and wait for GPU completion.

        Returns:
            int: The number of dispatches that were flushed.

        Raises:
            RuntimeError: If the command buffer completed with an error.
        """
        if self._encoder is not None:
            self._encoder.endEncoding()
            self._cmd_buffer.commit()
            self._cmd_buffer.waitUntilCompleted()

            if self._cmd_buffer.error():
                raise RuntimeError(
                    f"Metal command buffer error: {self._cmd_buffer.error()}"
                )

            count = self._dispatch_count
            self._encoder = None
            self._cmd_buffer = None
            self._dispatch_count = 0
            return count
        return 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def pending(self):
        """Number of dispatches encoded but not yet committed."""
        return self._dispatch_count

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def __del__(self):
        try:
            self.synchronize()
        except Exception:
            pass
