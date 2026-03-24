"""
torch.compile backend for triton-metal.

Registers triton-metal as a custom ``torch.compile`` backend that intercepts
computation graphs and runs supported operations on Apple Metal GPUs via the
triton-metal kernel library.

Usage::

    import torch
    from triton_metal.torch_compile_backend import metal_backend

    @torch.compile(backend=metal_backend)
    def my_model(x, y):
        return torch.matmul(x, y) + torch.relu(x)

    result = my_model(a, b)

You can also use the registered name directly::

    @torch.compile(backend="triton-metal")
    def my_model(x, y):
        ...
"""

from __future__ import annotations

import logging
from typing import List

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported-op mapping
# ---------------------------------------------------------------------------
# Maps torch op targets to our Metal wrapper functions.  The wrappers live
# below and each one tries the Metal path first, falling back to the original
# PyTorch op on any failure so the model still produces correct results.

_OP_TABLE: dict = {}  # populated lazily by _build_op_table()


def _build_op_table() -> dict:
    """Build the mapping from torch ops to Metal wrapper functions.

    Called once on first compilation so we don't pay import overhead at
    module load time.
    """
    table: dict = {}

    # -- matmul variants ----------------------------------------------------
    table[torch.matmul] = _metal_matmul_wrapper
    table[torch.mm] = _metal_matmul_wrapper
    # torch.ops.aten.mm.default is the decomposed form that dynamo often uses
    if hasattr(torch.ops, "aten"):
        try:
            table[torch.ops.aten.mm.default] = _metal_matmul_wrapper
        except AttributeError:
            pass
        try:
            table[torch.ops.aten.matmul.default] = _metal_matmul_wrapper
        except AttributeError:
            pass

    # -- activation functions -----------------------------------------------
    table[torch.nn.functional.relu] = _metal_relu_wrapper
    table[torch.relu] = _metal_relu_wrapper
    if hasattr(torch.ops, "aten"):
        try:
            table[torch.ops.aten.relu.default] = _metal_relu_wrapper
        except AttributeError:
            pass

    # -- softmax ------------------------------------------------------------
    table[torch.nn.functional.softmax] = _metal_softmax_wrapper
    if hasattr(torch.ops, "aten"):
        try:
            table[torch.ops.aten.softmax.default] = _metal_softmax_wrapper
        except AttributeError:
            pass

    # -- add (element-wise) -------------------------------------------------
    table[torch.add] = _metal_add_wrapper
    if hasattr(torch.ops, "aten"):
        try:
            table[torch.ops.aten.add.Tensor] = _metal_add_wrapper
        except AttributeError:
            pass

    return table


# ---------------------------------------------------------------------------
# Metal wrapper functions
# ---------------------------------------------------------------------------
# Each wrapper has the same signature as the original torch op.  It attempts
# to dispatch to the triton-metal kernel (via ``torch_ops``, which another
# agent is creating) and falls back silently on failure so correctness is
# never compromised.

def _metal_matmul_wrapper(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Metal-accelerated matrix multiply, with PyTorch fallback."""
    try:
        from .torch_ops import matmul
        return matmul(a, b)
    except Exception as exc:
        logger.debug("Metal matmul fallback: %s", exc)
        return torch.matmul(a, b)


def _metal_relu_wrapper(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Metal-accelerated ReLU, with PyTorch fallback."""
    try:
        from .torch_ops import relu
        return relu(x)
    except Exception as exc:
        logger.debug("Metal relu fallback: %s", exc)
        return torch.nn.functional.relu(x, inplace=inplace)


def _metal_softmax_wrapper(
    x: torch.Tensor,
    dim: int = -1,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Metal-accelerated softmax, with PyTorch fallback."""
    try:
        from .torch_ops import softmax
        return softmax(x, dim=dim)
    except Exception as exc:
        logger.debug("Metal softmax fallback: %s", exc)
        return torch.nn.functional.softmax(x, dim=dim, dtype=dtype)


def _metal_add_wrapper(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    alpha: float = 1,
) -> torch.Tensor:
    """Metal-accelerated element-wise add, with PyTorch fallback."""
    try:
        from .torch_ops import add
        if alpha != 1:
            # torch.add supports alpha scaling: out = a + alpha * b
            # Our kernel does plain add, so scale b first.
            b = b * alpha
        return add(a, b)
    except Exception as exc:
        logger.debug("Metal add fallback: %s", exc)
        return torch.add(a, b, alpha=alpha)


# ---------------------------------------------------------------------------
# The compiler entry-point
# ---------------------------------------------------------------------------

def metal_compiler(
    gm: torch.fx.GraphModule,
    example_inputs: List[torch.Tensor],
) -> torch.fx.GraphModule:
    """Custom ``torch.compile`` compiler that replaces supported FX ops with
    triton-metal kernels.

    This is a *graph-level* compiler: it walks the FX graph produced by
    TorchDynamo, swaps op targets for Metal-backed wrappers where possible,
    recompiles the graph, and returns it.  Unsupported ops remain untouched so
    PyTorch executes them as usual.

    Parameters
    ----------
    gm : torch.fx.GraphModule
        The FX graph captured by TorchDynamo.
    example_inputs : list[torch.Tensor]
        Representative inputs used for tracing (not modified).

    Returns
    -------
    torch.fx.GraphModule
        The (possibly rewritten) graph module ready for execution.
    """
    global _OP_TABLE
    if not _OP_TABLE:
        _OP_TABLE = _build_op_table()

    replaced = 0
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in _OP_TABLE:
            original_name = getattr(node.target, "__name__", str(node.target))
            node.target = _OP_TABLE[node.target]
            replaced += 1
            logger.debug("Replaced %s with Metal kernel", original_name)

    if replaced:
        gm.recompile()
        logger.info(
            "triton-metal backend: replaced %d op(s) with Metal kernels",
            replaced,
        )
    else:
        logger.debug("triton-metal backend: no ops to replace in this graph")

    return gm


# ---------------------------------------------------------------------------
# Public backend handle
# ---------------------------------------------------------------------------

metal_backend = metal_compiler
"""The backend object to pass to ``torch.compile(backend=metal_backend)``."""

# ---------------------------------------------------------------------------
# Register with TorchDynamo by name ("triton-metal")
# ---------------------------------------------------------------------------

try:
    from torch._dynamo import register_backend

    register_backend(name="triton-metal", compiler_fn=metal_compiler)
except (ImportError, AttributeError):
    # Older PyTorch builds may not expose register_backend.
    pass


__all__ = ["metal_backend", "metal_compiler"]
