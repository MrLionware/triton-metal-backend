"""MSL (Metal Shading Language) code generator for the Triton Metal backend.

This is the core translation layer of the entire Triton Metal backend. It takes
a lightweight kernel IR -- designed to mirror Triton's key operations without
requiring LLVM/MLIR to be built from source -- and emits valid Metal Shading
Language source code for Apple Silicon GPUs.

Architecture overview
---------------------
1. **IR nodes** -- A set of dataclass-based IR nodes (``ProgramId``,
   ``LoadOp``, ``StoreOp``, ``BinaryOp``, etc.) that correspond to
   Triton-IR / Triton-GPU-IR operations.  These are populated by the
   kernel compiler from Python kernel ASTs.

2. **KernelIR** -- A container that bundles the kernel name, argument
   metadata, the flat list of IR operations, and dispatch parameters
   (grid dimensions, block size, warp count).

3. **MSLCodeGenerator** -- A visitor-style code generator that walks the
   operation list and emits MSL code for each node.  It handles:
   - Kernel function signatures with Metal attribute annotations
   - Thread-position indexing (``threadgroup_position_in_grid``, etc.)
   - Elementwise, reduction, and pointer-arithmetic operations
   - Masked loads/stores
   - SIMD-group and threadgroup reductions via shuffle intrinsics
   - Type casting and constant materialisation

The generated MSL can be compiled to a ``.metallib`` binary using
``xcrun metal`` / ``xcrun metallib``, or at runtime via
``MTLDevice.newLibraryWithSource:options:error:``.

Usage
-----
>>> from triton_metal.msl_codegen import KernelIR, IRType, IRValue
>>> from triton_metal.msl_codegen import ProgramId, BinaryOp, generate_msl
>>> ir = KernelIR(
...     name="vector_add",
...     args=[("x_ptr", "f32", True), ("y_ptr", "f32", True),
...           ("out_ptr", "f32", True), ("n", "i32", False)],
...     operations=[...],
...     grid_dims=1, block_size=256, num_warps=4,
... )
>>> msl_source = generate_msl(ir)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import msl_templates

# ═══════════════════════════════════════════════════════════════════════════════
# IR Type System
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class IRType:
    """Type descriptor for an IR value.

    Attributes
    ----------
    dtype : str
        The scalar element type.  Uses Triton-style abbreviations:
        ``"f32"``, ``"f16"``, ``"bf16"``, ``"i32"``, ``"i1"``, etc.
    shape : tuple of int
        The shape of the value.  An empty tuple ``()`` denotes a scalar;
        a 1-element tuple like ``(256,)`` denotes a 1-D block of that
        size.
    """

    dtype: str
    shape: tuple = ()

    @property
    def is_scalar(self) -> bool:
        """Return ``True`` if this type represents a scalar (rank-0) value."""
        return len(self.shape) == 0

    @property
    def is_block(self) -> bool:
        """Return ``True`` if this type represents a block (rank >= 1) value."""
        return len(self.shape) > 0

    @property
    def numel(self) -> int:
        """Return the total number of elements in the type."""
        result = 1
        for s in self.shape:
            result *= s
        return result


@dataclass
class IRValue:
    """A named, typed value in the IR.

    Every operation produces zero or one ``IRValue`` results, and
    consumes zero or more ``IRValue`` operands.

    Attributes
    ----------
    name : str
        A unique name for this value (e.g. ``"v0"``, ``"pid_0"``,
        ``"mask"``).  The MSL code generator uses this as the C++
        variable name.
    type : IRType
        The type of this value.
    """

    name: str
    type: IRType


# ═══════════════════════════════════════════════════════════════════════════════
# IR Operation Nodes
# ═══════════════════════════════════════════════════════════════════════════════
# Each class corresponds to a TTIR / TTGIR operation.  The code generator
# dispatches on the class type to select the appropriate MSL emission logic.


@dataclass
class ProgramId:
    """Retrieve the program (threadgroup) index along a grid axis.

    Corresponds to ``tt.get_program_id`` in Triton IR, which maps to
    ``threadgroup_position_in_grid`` in Metal.

    Attributes
    ----------
    axis : int
        Grid axis (0, 1, or 2).
    result : IRValue
        The scalar ``i32`` / ``u32`` value holding the program id.
    """

    axis: int
    result: IRValue


@dataclass
class MakeRange:
    """Create a 1-D integer range ``[start, end)``.

    Corresponds to ``tt.make_range``.  In Metal this is lowered to an
    expression based on the thread's position within the threadgroup
    (``thread_position_in_threadgroup``).

    Attributes
    ----------
    start : int
        Inclusive start of the range.
    end : int
        Exclusive end of the range.
    result : IRValue
        A block-typed ``IRValue`` with shape ``(end - start,)``.
    """

    start: int
    end: int
    result: IRValue


@dataclass
class Splat:
    """Broadcast a scalar value to fill a block.

    Corresponds to ``tt.splat``.  Since each Metal thread handles one
    element, this is effectively a no-op -- the scalar is simply reused
    under a new name.

    Attributes
    ----------
    value : IRValue
        The scalar value to broadcast.
    result : IRValue
        The block-typed result (same scalar value, wider type).
    """

    value: IRValue
    result: IRValue


@dataclass
class LoadOp:
    """Load values from a device buffer, optionally masked.

    Corresponds to ``tt.load``.

    Attributes
    ----------
    ptr : IRValue
        Pointer (or pointer-offset) to read from.
    mask : IRValue or None
        Boolean mask.  When ``None``, the load is unconditional.
    other : IRValue or None
        Default value to use for lanes where ``mask`` is ``False``.
        When ``None``, zero is used.
    result : IRValue
        The loaded value.
    """

    ptr: IRValue
    mask: Optional[IRValue]
    other: Optional[IRValue]
    result: IRValue


@dataclass
class StoreOp:
    """Store values to a device buffer, optionally masked.

    Corresponds to ``tt.store``.

    Attributes
    ----------
    ptr : IRValue
        Pointer (or pointer-offset) to write to.
    value : IRValue
        The value to store.
    mask : IRValue or None
        Boolean mask.  When ``None``, the store is unconditional.
    """

    ptr: IRValue
    value: IRValue
    mask: Optional[IRValue]


@dataclass
class BinaryOp:
    """Elementwise binary arithmetic / logic operation.

    Corresponds to ``arith.addf``, ``arith.mulf``, ``arith.andi``, etc.

    Attributes
    ----------
    op : str
        Operation name.  One of ``"add"``, ``"sub"``, ``"mul"``,
        ``"div"``, ``"mod"``, ``"and"``, ``"or"``, ``"xor"``,
        ``"shl"``, ``"shr"``.
    lhs : IRValue
        Left-hand operand.
    rhs : IRValue
        Right-hand operand.
    result : IRValue
        The result value.
    """

    op: str
    lhs: IRValue
    rhs: IRValue
    result: IRValue


@dataclass
class UnaryOp:
    """Elementwise unary operation (math intrinsic or negation).

    Corresponds to ``math.exp``, ``math.log``, ``arith.negf``, etc.

    Attributes
    ----------
    op : str
        Operation name.  One of ``"exp"``, ``"exp2"``, ``"log"``,
        ``"log2"``, ``"sqrt"``, ``"rsqrt"``, ``"abs"``, ``"neg"``,
        ``"sin"``, ``"cos"``, ``"tanh"``, ``"floor"``, ``"ceil"``,
        ``"round"``.
    operand : IRValue
        The input value.
    result : IRValue
        The result value.
    """

    op: str
    operand: IRValue
    result: IRValue


@dataclass
class CompareOp:
    """Elementwise comparison operation.

    Corresponds to ``arith.cmpf`` / ``arith.cmpi``.

    Attributes
    ----------
    op : str
        Comparison predicate.  One of ``"lt"``, ``"le"``, ``"gt"``,
        ``"ge"``, ``"eq"``, ``"ne"``.
    lhs : IRValue
        Left-hand operand.
    rhs : IRValue
        Right-hand operand.
    result : IRValue
        A boolean (``i1``) result value.
    """

    op: str
    lhs: IRValue
    rhs: IRValue
    result: IRValue


@dataclass
class SelectOp:
    """Ternary select (``condition ? true_val : false_val``).

    Corresponds to ``arith.select``.

    Attributes
    ----------
    condition : IRValue
        Boolean condition.
    true_val : IRValue
        Value selected when ``condition`` is ``True``.
    false_val : IRValue
        Value selected when ``condition`` is ``False``.
    result : IRValue
        The selected value.
    """

    condition: IRValue
    true_val: IRValue
    false_val: IRValue
    result: IRValue


@dataclass
class ReduceOp:
    """Block-level reduction along an axis.

    Corresponds to ``tt.reduce``.  The MSL emission uses SIMD shuffle
    intrinsics for intra-warp reduction and threadgroup shared memory
    for cross-warp reduction.

    Attributes
    ----------
    op : str
        Reduction kind.  One of ``"sum"``, ``"max"``, ``"min"``.
    operand : IRValue
        The block value to reduce.
    axis : int
        The axis along which to reduce.
    result : IRValue
        The scalar reduction result.
    """

    op: str
    operand: IRValue
    axis: int
    result: IRValue


@dataclass
class CastOp:
    """Type-conversion (cast) operation.

    Corresponds to ``arith.extf``, ``arith.truncf``, ``arith.sitofp``,
    ``arith.fptosi``, etc.

    Attributes
    ----------
    operand : IRValue
        The input value.
    result : IRValue
        The output value with a different ``IRType.dtype``.
    """

    operand: IRValue
    result: IRValue


@dataclass
class ConstantOp:
    """Materialise a compile-time constant.

    Attributes
    ----------
    value : int or float
        The constant value.
    result : IRValue
        The IR value that holds the constant.
    """

    value: Union[int, float]
    result: IRValue


@dataclass
class AddPtrOp:
    """Pointer arithmetic (``ptr + offset``).

    Corresponds to ``tt.addptr``.  In the generated MSL this simply
    becomes pointer indexing (``ptr + offset``).

    Attributes
    ----------
    ptr : IRValue
        Base pointer value.
    offset : IRValue
        Integer offset to add (in units of the pointed-to element).
    result : IRValue
        The offset pointer.
    """

    ptr: IRValue
    offset: IRValue
    result: IRValue


# ═══════════════════════════════════════════════════════════════════════════════
# Kernel IR Container
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class KernelIR:
    """Complete IR representation of a single Triton kernel.

    This is the top-level data structure consumed by ``MSLCodeGenerator``.
    It bundles together all the information needed to emit a Metal
    compute kernel.

    Attributes
    ----------
    name : str
        Kernel function name (e.g. ``"vector_add"``).
    args : list of (str, str, bool)
        Kernel arguments.  Each entry is a tuple
        ``(arg_name, dtype_str, is_pointer)``.  ``dtype_str`` uses
        Triton-style type abbreviations (``"f32"``, ``"i32"``, etc.).
        ``is_pointer`` indicates whether the argument is a device buffer
        pointer or a scalar value.
    operations : list
        Flat list of IR operation nodes (``ProgramId``, ``BinaryOp``,
        ``LoadOp``, etc.) in execution order.
    grid_dims : int
        Number of grid dimensions (1, 2, or 3).
    block_size : int
        ``BLOCK_SIZE`` constant -- the number of elements processed per
        threadgroup.  This equals the number of threads per threadgroup
        when each thread handles exactly one element.
    num_warps : int
        Number of SIMD-groups (warps) per threadgroup.  The threadgroup
        size is ``num_warps * 32`` on Apple Silicon.
    """

    name: str
    args: List[Tuple[str, str, bool]]
    operations: list
    grid_dims: int = 1
    block_size: int = 256
    num_warps: int = 4


# ═══════════════════════════════════════════════════════════════════════════════
# MSL Code Generator
# ═══════════════════════════════════════════════════════════════════════════════

# Mapping from BinaryOp.op to the MSL infix operator or function call.
_BINARY_OP_SYMBOL: Dict[str, str] = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "mod": "%",
    "and": "&",
    "or": "|",
    "xor": "^",
    "shl": "<<",
    "shr": ">>",
}

# Mapping from CompareOp.op to the MSL comparison operator.
_COMPARE_OP_SYMBOL: Dict[str, str] = {
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
}

# Mapping from ReduceOp.op to (MSL combine expression, identity value).
# The combine expression uses placeholders ``{a}`` and ``{b}``.
_REDUCE_OP_INFO: Dict[str, Tuple[str, str]] = {
    "sum": ("{a} + {b}", "0"),
    "max": ("metal::max({a}, {b})", "-INFINITY"),
    "min": ("metal::min({a}, {b})", "INFINITY"),
}

# SIMD-group width on Apple Silicon.
_SIMD_WIDTH = 32


class MSLCodeGenerator:
    """Translates a ``KernelIR`` into Metal Shading Language source code.

    The generator walks the IR operation list once, emitting MSL code for
    each node.  It maintains indentation state, a monotonic variable
    counter (for temporaries), and a list of threadgroup memory
    declarations that are hoisted to the top of the kernel body.

    Parameters
    ----------
    kernel_ir : KernelIR
        The IR to translate.

    Example
    -------
    >>> gen = MSLCodeGenerator(kernel_ir)
    >>> msl_source = gen.generate()
    """

    def __init__(self, kernel_ir: KernelIR) -> None:
        self.ir: KernelIR = kernel_ir
        self.msl_lines: List[str] = []
        self.indent: int = 0
        self.var_counter: int = 0
        self.threadgroup_mem_decls: List[str] = []
        self._reduce_counter: int = 0
        self._needs_simd_lane: bool = False
        self._needs_simd_group: bool = False
        self._ptr_dtypes: Dict[str, str] = {}
        """Maps pointer argument names to their MSL element type."""

    # ─── Public API ───────────────────────────────────────────────────────

    def generate(self) -> str:
        """Generate the complete MSL source for the kernel.

        Returns
        -------
        str
            A self-contained MSL source string that can be compiled with
            ``xcrun metal`` or loaded at runtime via
            ``MTLDevice.newLibraryWithSource:options:error:``.
        """
        # Pre-scan: determine which thread-indexing attributes are needed.
        self._prescan_operations()

        # Build MSL.
        self._emit_header()
        self._emit_line()
        self._emit_kernel_signature()
        self._emit_thread_setup()

        # Emit each operation.
        for op in self.ir.operations:
            self._emit_operation(op)

        # Close the kernel function.
        self.indent -= 1
        self._emit_line("}")

        # If any threadgroup memory was declared during emission, we need
        # to splice it in right after the thread-setup section.
        return self._finalize()

    # ─── Pre-scan ─────────────────────────────────────────────────────────

    def _prescan_operations(self) -> None:
        """Walk the operations to determine which Metal attributes are needed.

        This sets ``_needs_simd_lane`` and ``_needs_simd_group`` if any
        reduction operation is present (since reductions require SIMD
        shuffle intrinsics).
        """
        for op in self.ir.operations:
            if isinstance(op, ReduceOp):
                self._needs_simd_lane = True
                self._needs_simd_group = True

    # ─── Header ───────────────────────────────────────────────────────────

    def _emit_header(self) -> None:
        """Emit the MSL header (includes and namespace declarations)."""
        self._emit_line("#include <metal_stdlib>")
        self._emit_line("using namespace metal;")

    # ─── Kernel Signature ─────────────────────────────────────────────────

    def _emit_kernel_signature(self) -> None:
        """Emit the ``kernel void`` function signature with Metal attributes.

        Buffer arguments receive ``[[buffer(N)]]`` attributes.  Pointer
        arguments are emitted as ``device <type>* name [[buffer(N)]]``,
        and scalar arguments as ``constant <type>& name [[buffer(N)]]``.
        Thread-position attributes are added after the kernel arguments.
        """
        sig_parts: List[str] = []

        # Kernel arguments.
        for buf_idx, (arg_name, dtype, is_pointer) in enumerate(self.ir.args):
            msl_type = self._dtype_to_msl(dtype)
            if is_pointer:
                sig_parts.append(
                    f"    device {msl_type}* {arg_name} [[buffer({buf_idx})]]"
                )
                self._ptr_dtypes[arg_name] = msl_type
            else:
                sig_parts.append(
                    f"    constant {msl_type}& {arg_name} [[buffer({buf_idx})]]"
                )

        # Thread-position attributes -- always include the threadgroup
        # position for program_id and the thread position within the
        # threadgroup for per-element indexing.
        thread_attrs = self._build_thread_attrs()
        sig_parts.extend(f"    {attr}" for attr in thread_attrs)

        lines: List[str] = []
        lines.append(f"kernel void {self.ir.name}(")
        for i, part in enumerate(sig_parts):
            comma = "," if i < len(sig_parts) - 1 else ""
            lines.append(f"{part}{comma}")
        lines.append(") {")
        for line in lines:
            self.msl_lines.append(line)
        self.indent += 1

    def _build_thread_attrs(self) -> List[str]:
        """Build the list of Metal thread-position attribute declarations.

        Returns
        -------
        list of str
            Metal attribute declarations for thread indexing.
        """
        attrs: List[str] = []

        # Threadgroup position (program_id).
        if self.ir.grid_dims == 1:
            attrs.append(
                "uint pid [[threadgroup_position_in_grid]]"
            )
        else:
            # Multi-dimensional grid: provide all axes via uint3.
            attrs.append(
                "uint3 pid [[threadgroup_position_in_grid]]"
            )

        # Thread position within the threadgroup (for element indexing).
        attrs.append(
            "uint tid [[thread_position_in_threadgroup]]"
        )

        # SIMD-group attributes for reductions.
        if self._needs_simd_lane:
            attrs.append(
                "uint simd_lane_id [[thread_index_in_simdgroup]]"
            )
        if self._needs_simd_group:
            attrs.append(
                "uint simd_group_id [[simdgroup_index_in_threadgroup]]"
            )

        return attrs

    # ─── Thread Setup ─────────────────────────────────────────────────────

    def _emit_thread_setup(self) -> None:
        """Emit thread-indexing boilerplate at the top of the kernel body.

        Defines the ``BLOCK_SIZE`` constant and computes the number of
        SIMD-groups if reductions are present.
        """
        self._emit_line(f"const uint BLOCK_SIZE = {self.ir.block_size};")

        if self._needs_simd_group:
            num_simdgroups = max(1, self.ir.num_warps)
            self._emit_line(
                f"const ushort num_simdgroups = {num_simdgroups};"
            )
        self._emit_line()

    # ─── Operation Dispatch ───────────────────────────────────────────────

    def _emit_operation(self, op: Any) -> None:
        """Dispatch an IR operation node to the appropriate emitter.

        Parameters
        ----------
        op : IR operation node
            One of the IR operation dataclasses (``ProgramId``,
            ``BinaryOp``, ``LoadOp``, etc.).

        Raises
        ------
        TypeError
            If the operation type is not recognised.
        """
        dispatch = {
            ProgramId: self._emit_program_id,
            MakeRange: self._emit_make_range,
            Splat: self._emit_splat,
            LoadOp: self._emit_load,
            StoreOp: self._emit_store,
            BinaryOp: self._emit_binary,
            UnaryOp: self._emit_unary,
            CompareOp: self._emit_compare,
            SelectOp: self._emit_select,
            ReduceOp: self._emit_reduce,
            CastOp: self._emit_cast,
            ConstantOp: self._emit_constant,
            AddPtrOp: self._emit_addptr,
        }

        emitter = dispatch.get(type(op))
        if emitter is None:
            raise TypeError(
                f"MSLCodeGenerator does not know how to emit "
                f"{type(op).__name__}"
            )
        emitter(op)

    # ─── Per-Operation Emitters ───────────────────────────────────────────

    def _emit_program_id(self, op: ProgramId) -> None:
        """Emit MSL for ``tt.get_program_id``.

        Maps to ``threadgroup_position_in_grid``.  For 1-D grids the
        attribute is a scalar ``uint``; for multi-dimensional grids it
        is a ``uint3`` indexed by axis.

        Parameters
        ----------
        op : ProgramId
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        if self.ir.grid_dims == 1:
            self._emit_line(
                f"{msl_type} {op.result.name} = ({msl_type})pid;"
            )
        else:
            axis_char = ["x", "y", "z"][op.axis]
            self._emit_line(
                f"{msl_type} {op.result.name} = ({msl_type})pid.{axis_char};"
            )

    def _emit_make_range(self, op: MakeRange) -> None:
        """Emit MSL for ``tt.make_range``.

        In Triton, ``tl.arange(0, BLOCK_SIZE)`` produces a vector
        ``[0, 1, ..., BLOCK_SIZE-1]``.  Since each Metal thread handles
        one element, the thread's index within the threadgroup (``tid``)
        directly provides the element's position in the range.

        If the range starts at a non-zero value, we add the offset.

        Parameters
        ----------
        op : MakeRange
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        if op.start == 0:
            self._emit_line(
                f"{msl_type} {op.result.name} = ({msl_type})tid;"
            )
        else:
            self._emit_line(
                f"{msl_type} {op.result.name} = ({msl_type})(tid + {op.start});"
            )

    def _emit_splat(self, op: Splat) -> None:
        """Emit MSL for ``tt.splat`` (scalar broadcast to block).

        Since each Metal thread processes one element, broadcasting a
        scalar to a block is a no-op -- the scalar value is simply
        aliased under a new variable name.

        Parameters
        ----------
        op : Splat
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        self._emit_line(
            f"{msl_type} {op.result.name} = {op.value.name};"
        )

    def _emit_load(self, op: LoadOp) -> None:
        """Emit MSL for ``tt.load``.

        Generates either a masked or unmasked load from a device buffer.

        - **Unmasked**: ``float val = ptr[idx];``
        - **Masked**: ``float val = (mask) ? ptr[idx] : other;``

        When ``op.other`` is ``None``, the default value for masked-out
        lanes is zero-initialised.

        Parameters
        ----------
        op : LoadOp
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)

        if op.mask is not None:
            # Masked load.
            if op.other is not None:
                other_expr = op.other.name
            else:
                other_expr = self._zero_literal(op.result.type.dtype)
            self._emit_line(
                f"{msl_type} {op.result.name} = "
                f"({op.mask.name}) ? *({op.ptr.name}) : {other_expr};"
            )
        else:
            # Unmasked load.
            self._emit_line(
                f"{msl_type} {op.result.name} = *({op.ptr.name});"
            )

    def _emit_store(self, op: StoreOp) -> None:
        """Emit MSL for ``tt.store``.

        Generates either a masked or unmasked store to a device buffer.

        - **Unmasked**: ``ptr[idx] = val;``
        - **Masked**: ``if (mask) { ptr[idx] = val; }``

        Parameters
        ----------
        op : StoreOp
            The IR node.
        """
        if op.mask is not None:
            self._emit_line(
                f"if ({op.mask.name}) {{ *({op.ptr.name}) = {op.value.name}; }}"
            )
        else:
            self._emit_line(
                f"*({op.ptr.name}) = {op.value.name};"
            )

    def _emit_binary(self, op: BinaryOp) -> None:
        """Emit MSL for an elementwise binary operation.

        Translates ``BinaryOp.op`` to the corresponding MSL infix
        operator.  For example, ``"add"`` becomes ``+``, ``"mul"``
        becomes ``*``.

        Parameters
        ----------
        op : BinaryOp
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        symbol = _BINARY_OP_SYMBOL.get(op.op)

        if symbol is None:
            raise ValueError(
                f"Unknown binary operation: {op.op!r}. "
                f"Supported: {sorted(_BINARY_OP_SYMBOL.keys())}"
            )

        self._emit_line(
            f"{msl_type} {op.result.name} = "
            f"{op.lhs.name} {symbol} {op.rhs.name};"
        )

    def _emit_unary(self, op: UnaryOp) -> None:
        """Emit MSL for an elementwise unary operation.

        Most unary ops map to ``metal::`` math functions.  Negation
        (``"neg"``) is special-cased as a prefix ``-``.

        Parameters
        ----------
        op : UnaryOp
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)

        if op.op == "neg":
            self._emit_line(
                f"{msl_type} {op.result.name} = -{op.operand.name};"
            )
            return

        # Look up the Metal math function.
        metal_func = msl_templates.MATH_FUNC_MAP.get(op.op)
        if metal_func is None:
            raise ValueError(
                f"Unknown unary operation: {op.op!r}. "
                f"Supported: {sorted(msl_templates.MATH_FUNC_MAP.keys())} "
                f"plus 'neg'."
            )

        self._emit_line(
            f"{msl_type} {op.result.name} = "
            f"{metal_func}({op.operand.name});"
        )

    def _emit_compare(self, op: CompareOp) -> None:
        """Emit MSL for an elementwise comparison operation.

        Produces a ``bool`` result using the corresponding MSL
        comparison operator.

        Parameters
        ----------
        op : CompareOp
            The IR node.
        """
        symbol = _COMPARE_OP_SYMBOL.get(op.op)
        if symbol is None:
            raise ValueError(
                f"Unknown comparison operation: {op.op!r}. "
                f"Supported: {sorted(_COMPARE_OP_SYMBOL.keys())}"
            )

        self._emit_line(
            f"bool {op.result.name} = "
            f"{op.lhs.name} {symbol} {op.rhs.name};"
        )

    def _emit_select(self, op: SelectOp) -> None:
        """Emit MSL for a ternary select operation.

        Uses the C++ ternary operator: ``condition ? true_val : false_val``.

        Parameters
        ----------
        op : SelectOp
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        self._emit_line(
            f"{msl_type} {op.result.name} = "
            f"{op.condition.name} ? {op.true_val.name} : {op.false_val.name};"
        )

    def _emit_reduce(self, op: ReduceOp) -> None:
        """Emit MSL for a block-level reduction.

        The reduction is performed in two stages:

        1. **SIMD-group (warp-level) reduction** using
           ``simd_shuffle_xor``.  Each SIMD-group of 32 threads reduces
           its local values to a single result in lane 0.

        2. **Cross-SIMD-group reduction** using threadgroup shared
           memory.  Lane 0 of each SIMD-group writes its partial result
           to shared memory, then the first SIMD-group performs a
           final shuffle reduction across all partial results.

        Parameters
        ----------
        op : ReduceOp
            The IR node.
        """
        reduce_info = _REDUCE_OP_INFO.get(op.op)
        if reduce_info is None:
            raise ValueError(
                f"Unknown reduction operation: {op.op!r}. "
                f"Supported: {sorted(_REDUCE_OP_INFO.keys())}"
            )

        combine_template, identity = reduce_info
        msl_type = self._dtype_to_msl(op.operand.type.dtype)
        result_name = op.result.name
        input_name = op.operand.name
        reduce_id = self._reduce_counter
        self._reduce_counter += 1
        shared_name = f"shared_reduce_{reduce_id}"

        # Calculate the number of SIMD-groups and the next power of 2
        # for the cross-SIMD-group reduction.
        num_simdgroups = max(1, self.ir.num_warps)
        num_simdgroups_rounded = self._next_power_of_two(num_simdgroups)

        # Declare threadgroup shared memory (will be spliced into the
        # kernel body during finalization).
        self.threadgroup_mem_decls.append(
            f"threadgroup {msl_type} {shared_name}[{num_simdgroups}];"
        )

        # Build the combine expression as a lambda-like substitution.
        def combine(a: str, b: str) -> str:
            return combine_template.format(a=a, b=b)

        # Declare the result variable *outside* the reduction block so it
        # remains in scope for subsequent operations.
        self._emit_line(f"{msl_type} {result_name};")
        self._emit_line(f"// Reduction: {op.op}")
        self._emit_line("{")
        self.indent += 1

        # Local variable for the reduction accumulator.
        self._emit_line(f"{msl_type} reduce_val = {input_name};")

        # Step 1: SIMD-group reduction via shuffle.
        self._emit_line()
        self._emit_line("// Step 1: SIMD-group reduction")
        self._emit_line(
            "for (ushort offset = 16; offset > 0; offset >>= 1) {"
        )
        self.indent += 1
        combined = combine("reduce_val", "simd_shuffle_xor(reduce_val, offset)")
        self._emit_line(f"reduce_val = {combined};")
        self.indent -= 1
        self._emit_line("}")

        # Step 2: Cross-SIMD-group reduction via threadgroup memory.
        self._emit_line()
        self._emit_line("// Step 2: Cross-SIMD-group reduction via shared memory")
        self._emit_line(f"if (simd_lane_id == 0) {{")
        self.indent += 1
        self._emit_line(f"{shared_name}[simd_group_id] = reduce_val;")
        self.indent -= 1
        self._emit_line("}")
        self._emit_line("threadgroup_barrier(mem_flags::mem_threadgroup);")
        self._emit_line()

        # Step 3: First SIMD-group gathers and reduces the partial results.
        self._emit_line("// Step 3: Final reduction in first SIMD-group")
        self._emit_line("if (simd_group_id == 0) {")
        self.indent += 1
        self._emit_line(
            f"reduce_val = (simd_lane_id < {num_simdgroups}) "
            f"? {shared_name}[simd_lane_id] : ({msl_type}){identity};"
        )
        half_rounded = num_simdgroups_rounded // 2
        if half_rounded > 0:
            self._emit_line(
                f"for (ushort offset = {half_rounded}; offset > 0; "
                f"offset >>= 1) {{"
            )
            self.indent += 1
            combined_final = combine(
                "reduce_val", "simd_shuffle_xor(reduce_val, offset)"
            )
            self._emit_line(f"reduce_val = {combined_final};")
            self.indent -= 1
            self._emit_line("}")
        self.indent -= 1
        self._emit_line("}")

        # Write the final reduction result to the outer-scope variable.
        self._emit_line(f"{result_name} = reduce_val;")

        self.indent -= 1
        self._emit_line("}")

    def _emit_cast(self, op: CastOp) -> None:
        """Emit MSL for a type-conversion (cast) operation.

        Uses a C-style cast ``(target_type)(operand)`` which is valid in
        MSL for numeric type conversions.

        Parameters
        ----------
        op : CastOp
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        self._emit_line(
            f"{msl_type} {op.result.name} = "
            f"({msl_type})({op.operand.name});"
        )

    def _emit_constant(self, op: ConstantOp) -> None:
        """Emit MSL for a constant value.

        Integer constants are emitted without a decimal point; floating-
        point constants include a suffix ``f`` for ``float`` or ``h``
        for ``half``.

        Parameters
        ----------
        op : ConstantOp
            The IR node.
        """
        msl_type = self._dtype_to_msl(op.result.type.dtype)
        val_str = self._format_constant(op.value, op.result.type.dtype)
        self._emit_line(
            f"{msl_type} {op.result.name} = {val_str};"
        )

    def _emit_addptr(self, op: AddPtrOp) -> None:
        """Emit MSL for pointer arithmetic (``tt.addptr``).

        Produces ``auto result = ptr + offset;`` which yields a
        correctly-typed pointer.  The ``auto`` keyword is valid in
        Metal Shading Language (which is based on C++14).

        Parameters
        ----------
        op : AddPtrOp
            The IR node.
        """
        # Determine the pointer element type for a proper declaration.
        # Walk back to find the base pointer's type.
        ptr_msl_type = self._resolve_ptr_type(op.ptr.name)
        self._emit_line(
            f"device {ptr_msl_type}* {op.result.name} = "
            f"{op.ptr.name} + {op.offset.name};"
        )

    # ─── Type Helpers ─────────────────────────────────────────────────────

    def _dtype_to_msl(self, dtype: str) -> str:
        """Convert a Triton IR dtype string to the corresponding MSL type.

        Falls back to the dtype string itself if no mapping is found, so
        that custom / pass-through types do not cause hard failures.

        Parameters
        ----------
        dtype : str
            Triton-style type string (e.g. ``"f32"``, ``"i32"``).

        Returns
        -------
        str
            MSL type string (e.g. ``"float"``, ``"int"``).
        """
        return msl_templates.DTYPE_MAP.get(dtype, dtype)

    def _zero_literal(self, dtype: str) -> str:
        """Return the zero literal appropriate for the given dtype.

        Parameters
        ----------
        dtype : str
            Triton-style type string.

        Returns
        -------
        str
            A zero literal (e.g. ``"0.0f"`` for ``"f32"``,
            ``"(half)0.0"`` for ``"f16"``, ``"0"`` for integer types).
        """
        if dtype in ("f32",):
            return "0.0f"
        elif dtype in ("f16",):
            return "(half)0.0"
        elif dtype in ("bf16",):
            return "(bfloat)0.0"
        elif dtype in ("f64",):
            return "0.0"
        else:
            return "0"

    def _format_constant(self, value: Union[int, float], dtype: str) -> str:
        """Format a constant value as an MSL literal.

        Parameters
        ----------
        value : int or float
            The constant value.
        dtype : str
            The Triton-style type string.

        Returns
        -------
        str
            The formatted MSL literal.
        """
        if isinstance(value, float):
            if math.isinf(value):
                return "INFINITY" if value > 0 else "-INFINITY"
            if math.isnan(value):
                return "NAN"
            if dtype in ("f32",):
                return f"{value}f"
            elif dtype in ("f16",):
                return f"(half){value}"
            elif dtype in ("bf16",):
                return f"(bfloat){value}"
            else:
                return str(value)
        else:
            # Integer constant.
            if dtype in ("u32", "u16", "u8"):
                return f"{value}u"
            return str(value)

    def _resolve_ptr_type(self, ptr_name: str) -> str:
        """Resolve the MSL element type of a pointer-typed value.

        Checks the kernel argument list for a matching pointer argument.
        If the pointer was produced by an ``AddPtrOp``, we walk back
        through the operations to find the original base pointer's type.

        Falls back to ``"float"`` when the type cannot be determined.

        Parameters
        ----------
        ptr_name : str
            The variable name of the pointer value.

        Returns
        -------
        str
            The MSL element type (e.g. ``"float"``, ``"int"``).
        """
        # Direct match against kernel arguments.
        if ptr_name in self._ptr_dtypes:
            return self._ptr_dtypes[ptr_name]

        # Walk the operations to find an AddPtrOp that produced this
        # pointer, and recursively resolve its base pointer's type.
        for op in self.ir.operations:
            if isinstance(op, AddPtrOp) and op.result.name == ptr_name:
                resolved = self._resolve_ptr_type(op.ptr.name)
                # Cache for future lookups.
                self._ptr_dtypes[ptr_name] = resolved
                return resolved

        # Fallback: use the result type if available.  This covers cases
        # where the pointer was produced by an operation we don't track.
        return "float"

    # ─── Utility Methods ──────────────────────────────────────────────────

    @staticmethod
    def _next_power_of_two(n: int) -> int:
        """Return the smallest power of two >= *n*.

        Parameters
        ----------
        n : int
            A positive integer.

        Returns
        -------
        int
            The next power of two.
        """
        if n <= 0:
            return 1
        n -= 1
        n |= n >> 1
        n |= n >> 2
        n |= n >> 4
        n |= n >> 8
        n |= n >> 16
        return n + 1

    def _emit_line(self, text: str = "") -> None:
        """Append an indented line of MSL code.

        Parameters
        ----------
        text : str
            The line content (without leading whitespace or trailing
            newline).  An empty string emits a blank line.
        """
        if text:
            self.msl_lines.append("    " * self.indent + text)
        else:
            self.msl_lines.append("")

    def _emit_raw(self, text: str) -> None:
        """Append raw text to the output without indentation processing.

        Parameters
        ----------
        text : str
            Raw MSL text to append (may contain newlines).
        """
        # Append without adding a newline -- the caller controls formatting.
        if self.msl_lines:
            self.msl_lines[-1] += text
        else:
            self.msl_lines.append(text)

    def _fresh_var(self, prefix: str = "tmp") -> str:
        """Generate a fresh variable name.

        Parameters
        ----------
        prefix : str
            Prefix for the variable name.

        Returns
        -------
        str
            A unique variable name like ``"tmp_0"``, ``"tmp_1"``, etc.
        """
        name = f"{prefix}_{self.var_counter}"
        self.var_counter += 1
        return name

    def _finalize(self) -> str:
        """Assemble the final MSL source string.

        If any threadgroup memory declarations were emitted during code
        generation (e.g. by ``_emit_reduce``), they are spliced into
        the kernel body immediately after the thread-setup section.

        Returns
        -------
        str
            The complete MSL source code.
        """
        if not self.threadgroup_mem_decls:
            return "\n".join(self.msl_lines) + "\n"

        # Find the insertion point: the first blank line inside the
        # kernel body (emitted by _emit_thread_setup as a separator).
        insert_idx = None
        # The kernel body starts after the line containing ") {".
        body_start = 0
        for i, line in enumerate(self.msl_lines):
            if line.rstrip().endswith(") {"):
                body_start = i + 1
                break

        # Find the blank line separator after thread setup.
        for i in range(body_start, len(self.msl_lines)):
            if self.msl_lines[i].strip() == "":
                insert_idx = i
                break

        if insert_idx is None:
            insert_idx = body_start

        # Build the threadgroup memory declaration block.
        tg_lines = []
        tg_lines.append("    // Threadgroup shared memory for reductions")
        for decl in self.threadgroup_mem_decls:
            tg_lines.append("    " + decl)
        tg_lines.append("")

        # Splice in the declarations.
        final_lines = (
            self.msl_lines[:insert_idx]
            + tg_lines
            + self.msl_lines[insert_idx:]
        )

        return "\n".join(final_lines) + "\n"


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience Function
# ═══════════════════════════════════════════════════════════════════════════════


def generate_msl(kernel_ir: KernelIR) -> str:
    """Generate Metal Shading Language source code from a kernel IR.

    This is the primary entry point for MSL code generation.  It creates
    an ``MSLCodeGenerator``, runs the generation pipeline, and returns
    the complete MSL source string.

    Parameters
    ----------
    kernel_ir : KernelIR
        The kernel IR to translate.

    Returns
    -------
    str
        A self-contained MSL source string ready for compilation.

    Example
    -------
    >>> ir = KernelIR(
    ...     name="vector_add",
    ...     args=[("x_ptr", "f32", True), ("y_ptr", "f32", True),
    ...           ("out_ptr", "f32", True), ("n", "i32", False)],
    ...     operations=[...],
    ...     grid_dims=1, block_size=256, num_warps=4,
    ... )
    >>> msl_source = generate_msl(ir)
    >>> print(msl_source)
    #include <metal_stdlib>
    using namespace metal;
    ...
    """
    return MSLCodeGenerator(kernel_ir).generate()
