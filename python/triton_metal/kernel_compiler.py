"""
Kernel compiler for the Triton Metal backend.

Provides the ``@metal_jit`` decorator that takes a Triton-style Python kernel
function and compiles it to run on Apple Metal GPUs.  The pipeline is:

    @metal_jit decorated function
        -> trace with TracerValue objects
        -> list of IR ops (dicts)
        -> MSL source code generation
        -> compile_metal_source() -> MTLLibrary
        -> create_compute_pipeline() -> MTLComputePipelineState
        -> MetalLauncher.launch() -> results written back to numpy arrays

Usage example::

    import triton_metal.language as tl
    from triton_metal.kernel_compiler import metal_jit

    @metal_jit
    def vector_add(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        a = tl.load(a_ptr + offsets, mask=mask)
        b = tl.load(b_ptr + offsets, mask=mask)
        tl.store(c_ptr + offsets, a + b, mask=mask)

    a = np.random.randn(1024).astype(np.float32)
    b = np.random.randn(1024).astype(np.float32)
    c = np.zeros(1024, dtype=np.float32)
    grid = (triton_metal.language.cdiv(1024, 256),)
    vector_add[(grid)](a, b, c, 1024, BLOCK_SIZE=256)
    assert np.allclose(c, a + b)
"""

from __future__ import annotations

import ctypes
import inspect
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import language as tl
from .language import TracerValue, _get_trace_ops, _record_op, _reset_names, _reset_trace
from .metal_utils import compile_metal_source, create_compute_pipeline, get_metal_device
from .msl_templates import DTYPE_MAP, MSL_HEADER

# ---------------------------------------------------------------------------
# Numpy dtype -> IR dtype mapping
# ---------------------------------------------------------------------------
_NP_DTYPE_TO_IR: Dict[np.dtype, str] = {
    np.dtype("float16"): "f16",
    np.dtype("float32"): "f32",
    np.dtype("float64"): "f64",
    np.dtype("int8"): "i8",
    np.dtype("int16"): "i16",
    np.dtype("int32"): "i32",
    np.dtype("int64"): "i64",
    np.dtype("uint8"): "u8",
    np.dtype("uint16"): "u16",
    np.dtype("uint32"): "u32",
}

# MSL type for scalar arguments passed via setBytes
_SCALAR_TO_MSL: Dict[type, str] = {
    int: "int",
    float: "float",
}

# struct format for scalar arguments
_SCALAR_TO_STRUCT: Dict[type, str] = {
    int: "i",   # 4-byte signed int
    float: "f",  # 4-byte float
}


# ---------------------------------------------------------------------------
# MSL code generator from traced ops
# ---------------------------------------------------------------------------

class MSLGenerator:
    """Generates Metal Shading Language source from a list of traced ops.

    Parameters
    ----------
    kernel_name : str
        Name of the kernel function.
    param_info : list of dict
        Each dict has keys: ``name``, ``is_ptr``, ``dtype``, ``msl_type``.
        Pointer params come first, then scalars.
    ops : list of dict
        Traced operations from the language module.
    constexprs : dict
        Compile-time constant name -> value.
    """

    def __init__(
        self,
        kernel_name: str,
        param_info: List[dict],
        ops: List[dict],
        constexprs: Dict[str, Any],
    ):
        self.kernel_name = kernel_name
        self.param_info = param_info
        self.ops = ops
        self.constexprs = constexprs
        # Track which variable names map to vector (block) operations vs scalars
        self._vector_vars: set = set()

    def generate(self) -> str:
        """Generate the complete MSL source string."""
        lines: List[str] = []
        lines.append(MSL_HEADER)
        lines.append("")

        # Build kernel signature
        args_parts: List[str] = []
        buf_idx = 0

        for p in self.param_info:
            if p["is_ptr"]:
                msl_dtype = DTYPE_MAP.get(p["dtype"], "float")
                args_parts.append(
                    f"    device {msl_dtype}* {p['name']} [[buffer({buf_idx})]]"
                )
                buf_idx += 1

        for p in self.param_info:
            if not p["is_ptr"]:
                msl_dtype = p["msl_type"]
                args_parts.append(
                    f"    constant {msl_dtype}& {p['name']} [[buffer({buf_idx})]]"
                )
                buf_idx += 1

        # Add threadgroup position
        args_parts.append(
            "    uint tgid [[threadgroup_position_in_grid]]"
        )

        lines.append(f"kernel void {self.kernel_name}(")
        lines.append(",\n".join(args_parts))
        lines.append(") {")

        # Generate body
        body_lines = self._generate_body()
        for bl in body_lines:
            lines.append("    " + bl)

        lines.append("}")
        lines.append("")

        return "\n".join(lines)

    def _generate_body(self) -> List[str]:
        """Convert traced ops into MSL statements."""
        body: List[str] = []

        for op in self.ops:
            op_type = op["type"]

            if op_type == "program_id":
                # Map to threadgroup_position_in_grid
                body.append(f"uint {op['result']} = tgid;")

            elif op_type == "arange":
                start = op["start"]
                end = op["end"]
                try:
                    size = int(end) - int(start)
                except (ValueError, TypeError):
                    size = end
                self._vector_vars.add(op["result"])
                # We will unroll or use a thread-local index approach.
                # For block-level operations, we declare a local array
                # but actually we generate a per-element loop approach.
                # However, for Metal we typically use thread_position_in_grid.
                # For Triton-style block programming, each threadgroup processes
                # a block. We'll generate code that uses a loop over the block.
                body.append(f"// arange({start}, {end})")

            elif op_type == "binary":
                result = op["result"]
                lhs = self._resolve_name(op["lhs"])
                rhs = self._resolve_name(op["rhs"])
                msl_op = self._binary_op_symbol(op["op"])

                if op.get("shape") and op["shape"]:
                    self._vector_vars.add(result)

                if self._is_vector(op.get("lhs", "")) or self._is_vector(op.get("rhs", "")):
                    self._vector_vars.add(result)
                    # Vector binary op -- handled in the loop
                    body.append(f"// vec {result} = {lhs} {msl_op} {rhs}")
                else:
                    body.append(f"auto {result} = {lhs} {msl_op} {rhs};")

            elif op_type == "compare":
                result = op["result"]
                lhs = self._resolve_name(op["lhs"])
                rhs = self._resolve_name(op["rhs"])
                cmp_op = self._compare_op_symbol(op["op"])

                if self._is_vector(op.get("lhs", "")) or self._is_vector(op.get("rhs", "")):
                    self._vector_vars.add(result)
                    body.append(f"// vec compare {result} = {lhs} {cmp_op} {rhs}")
                else:
                    body.append(f"bool {result} = ({lhs} {cmp_op} {rhs});")

            elif op_type == "load":
                result = op["result"]
                ptr_expr = op["ptr"]
                mask = op.get("mask")
                other = op.get("other", 0.0)
                if op.get("shape") and op["shape"]:
                    self._vector_vars.add(result)
                body.append(f"// load {result} from {ptr_expr}")

            elif op_type == "store":
                ptr_expr = op["ptr"]
                value = op["value"]
                mask = op.get("mask")
                body.append(f"// store {value} to {ptr_expr}")

            elif op_type == "math":
                result = op["result"]
                math_op = op["op"]
                args = op["args"]
                if op.get("shape") and op["shape"]:
                    self._vector_vars.add(result)
                body.append(f"// math {math_op}({', '.join(args)}) -> {result}")

            elif op_type == "where":
                result = op["result"]
                if op.get("shape") and op["shape"]:
                    self._vector_vars.add(result)
                body.append(f"// where -> {result}")

            elif op_type == "reduce":
                result = op["result"]
                body.append(f"// reduce {op['op']} -> {result}")

            elif op_type == "cast":
                result = op["result"]
                body.append(f"// cast {op['input']} -> {result}")

            elif op_type == "zeros":
                result = op["result"]
                body.append(f"// zeros -> {result}")

            elif op_type == "unary":
                result = op["result"]
                body.append(f"// unary {op['op']} -> {result}")

        # Now generate the actual vectorised loop body.
        # We re-walk the ops and generate a for-loop over the block elements.
        actual_body = self._generate_block_loop()
        return actual_body

    def _generate_block_loop(self) -> List[str]:
        """Generate per-element loops for block-level operations, split into
        phases separated by reduce ops.

        Multi-reduction kernels (e.g. softmax) need several passes over the
        block data.  Each reduce op ends one phase; its result becomes a scalar
        available to subsequent phases.  Stores of purely scalar / reduce
        values are deferred to after all loops.

        Algorithm
        ---------
        1. Scan ops in order, collecting them into the current phase.
        2. When a reduce op is encountered it ends the current phase (its
           accumulation lives inside that phase's loop).
        3. A new phase starts — the reduce result is now a scalar.
        4. Stores whose value depends only on scalars / reduce results (not on
           block values from the current phase) are deferred to post-loops.
        """
        body: List[str] = []

        # -- Discover setup ops ---------------------------------------------------
        block_size_var = None
        arange_result = None
        arange_start = 0
        pid_var = None

        for op in self.ops:
            if op["type"] == "arange" and arange_result is None:
                arange_result = op["result"]
                arange_start = op["start"]
                try:
                    block_size_var = int(op["end"]) - int(op["start"])
                except (ValueError, TypeError):
                    block_size_var = op["end"]
            if op["type"] == "program_id" and pid_var is None:
                pid_var = op["result"]

        if arange_result is None:
            return self._generate_scalar_ops()

        block_size_const = block_size_var

        # Emit setup: program_id
        if pid_var:
            body.append(f"uint {pid_var} = tgid;")

        # -- Build reduce metadata ------------------------------------------------
        reduce_accum_map: Dict[str, Tuple[str, str, str, str]] = {}
        for op in self.ops:
            if op["type"] != "reduce":
                continue
            result = op["result"]
            reduce_type = op["op"]
            dtype_str = DTYPE_MAP.get(op.get("dtype", "f32"), "float")
            if reduce_type == "max":
                identity = "-INFINITY"
            elif reduce_type == "min":
                identity = "INFINITY"
            else:
                identity = "0.0"
            accum_var = f"_accum_{result}"
            reduce_accum_map[result] = (accum_var, reduce_type, identity, dtype_str)

        # Set of reduce result names that have been finalised (available as
        # scalars to later phases).
        finalised_reduces: set = set()

        # -- Split ops into phases ------------------------------------------------
        # Each phase is a list of ops that execute inside one for-loop.
        # A reduce op is the *last* op of its phase.
        phases: List[List[dict]] = []
        current_phase: List[dict] = []
        # Stores that only reference scalar / reduce values go here.
        post_loop_stores: List[dict] = []

        for op in self.ops:
            otype = op["type"]

            # Setup ops are emitted once above — skip them.
            if otype in ("program_id", "arange"):
                continue

            if otype == "reduce":
                current_phase.append(op)
                phases.append(current_phase)
                current_phase = []
                continue

            if otype == "store":
                # A store whose value is a finalised reduce result (or a
                # scalar expression that doesn't depend on any block value in
                # the current phase) should be deferred.
                val_name = op.get("value")
                if val_name in finalised_reduces or val_name in reduce_accum_map:
                    post_loop_stores.append(op)
                    continue

            current_phase.append(op)

            # Track finalised reduces so that later stores can detect them.
            if otype == "reduce":
                finalised_reduces.add(op["result"])

        # If there are remaining ops after the last reduce, they form the
        # final phase.
        if current_phase:
            phases.append(current_phase)

        # Re-scan post_loop_stores: some stores may reference values computed
        # *from* reduce results via binary/math ops that haven't been placed
        # in any phase yet.  These computed values will still be available as
        # scalar expressions after all loops because their inputs (reduce
        # results) are scalars.

        # -- Shared expression state across phases --------------------------------
        # The expr_map carries forward across phases so that reduce results
        # from earlier phases can be used in later ones.
        expr_map: Dict[str, str] = {}
        if pid_var:
            expr_map[pid_var] = pid_var

        for name, val in self.constexprs.items():
            expr_map[name] = str(val)

        ptr_names: set = set()
        for p in self.param_info:
            if p["is_ptr"]:
                expr_map[p["name"]] = p["name"]
                ptr_names.add(p["name"])
            else:
                expr_map[p["name"]] = p["name"]

        # ptr_decomp is rebuilt inside each phase (the _i variable is local to
        # the loop) but pointer parameter names persist.
        # Pointer decompositions that are the same across phases are rebuilt
        # because they depend on _i.

        # -- Emit each phase as its own loop --------------------------------------
        for phase_idx, phase_ops in enumerate(phases):
            # Find if this phase has a reduce op at the end.
            phase_reduce_op = None
            if phase_ops and phase_ops[-1]["type"] == "reduce":
                phase_reduce_op = phase_ops[-1]

            # Declare accumulator before the loop if this phase ends with a
            # reduce.
            if phase_reduce_op:
                result = phase_reduce_op["result"]
                accum_var, rtype, identity, dtype_str = reduce_accum_map[result]
                body.append(f"{dtype_str} {accum_var} = {identity};")

            body.append(f"for (uint _i = 0; _i < {block_size_const}; _i++) {{")

            indent = "    "

            # Reset per-phase loop-local state.
            # _i-dependent expressions must be recomputed each phase.
            phase_expr_map: Dict[str, str] = dict(expr_map)
            if arange_result:
                phase_expr_map[arange_result] = (
                    f"(_i + {arange_start})" if arange_start else "_i"
                )

            ptr_decomp: Dict[str, Tuple[str, str]] = {}

            # Build the list of ops to emit inside this phase's loop.
            # For phase N, we must re-emit all non-reduce, non-store ops
            # from phases 0..N-1 so that _i-dependent values (loads, pointer
            # arithmetic, mask comparisons, math on loaded values) are
            # re-declared in this loop's scope.
            loop_ops: List[dict] = []
            for prior_idx in range(phase_idx):
                for prior_op in phases[prior_idx]:
                    if prior_op["type"] not in ("reduce", "store"):
                        loop_ops.append(prior_op)
            loop_ops.extend(phase_ops)

            for op in loop_ops:
                op_type = op["type"]

                if op_type == "binary":
                    result = op["result"]
                    lhs_name = op["lhs"]
                    rhs_name = op["rhs"]
                    lhs = self._resolve_expr(lhs_name, phase_expr_map)
                    rhs = self._resolve_expr(rhs_name, phase_expr_map)
                    sym = self._binary_op_symbol(op["op"])

                    if op["op"] == "add" and lhs_name in ptr_names:
                        ptr_decomp[result] = (lhs_name, rhs)
                        phase_expr_map[result] = f"({lhs} + {rhs})"
                    elif op["op"] == "add" and rhs_name in ptr_names:
                        ptr_decomp[result] = (rhs_name, lhs)
                        phase_expr_map[result] = f"({rhs} + {lhs})"
                    else:
                        expr = f"({lhs} {sym} {rhs})"
                        phase_expr_map[result] = expr

                elif op_type == "compare":
                    result = op["result"]
                    lhs = self._resolve_expr(op["lhs"], phase_expr_map)
                    rhs = self._resolve_expr(op["rhs"], phase_expr_map)
                    sym = self._compare_op_symbol(op["op"])
                    phase_expr_map[result] = f"({lhs} {sym} {rhs})"

                elif op_type == "load":
                    result = op["result"]
                    ptr_var = op["ptr"]
                    mask_name = op.get("mask")
                    other_raw = op.get("other", 0.0)
                    other = (
                        self._float_to_msl(float(other_raw))
                        if other_raw is not None
                        else "0.0"
                    )
                    dtype_str = DTYPE_MAP.get(op.get("dtype", "f32"), "float")

                    if ptr_var in ptr_decomp:
                        base, index = ptr_decomp[ptr_var]
                        access_expr = f"{base}[{index}]"
                    else:
                        ptr_expr = self._resolve_expr(ptr_var, phase_expr_map)
                        access_expr = f"{ptr_expr}[0]"

                    if mask_name:
                        mask_expr = self._resolve_expr(mask_name, phase_expr_map)
                        body.append(
                            f"{indent}{dtype_str} {result} = {mask_expr} ? "
                            f"{access_expr} : ({dtype_str}){other};"
                        )
                    else:
                        body.append(
                            f"{indent}{dtype_str} {result} = {access_expr};"
                        )
                    phase_expr_map[result] = result

                elif op_type == "store":
                    ptr_var = op["ptr"]
                    value_expr = self._resolve_expr(op["value"], phase_expr_map)
                    mask_name = op.get("mask")

                    if ptr_var in ptr_decomp:
                        base, index = ptr_decomp[ptr_var]
                        access_expr = f"{base}[{index}]"
                    else:
                        ptr_expr = self._resolve_expr(ptr_var, phase_expr_map)
                        access_expr = f"{ptr_expr}[0]"

                    if mask_name:
                        mask_expr = self._resolve_expr(mask_name, phase_expr_map)
                        body.append(f"{indent}if ({mask_expr}) {{")
                        body.append(f"{indent}    {access_expr} = {value_expr};")
                        body.append(f"{indent}}}")
                    else:
                        body.append(f"{indent}{access_expr} = {value_expr};")

                elif op_type == "math":
                    result = op["result"]
                    math_op = op["op"]
                    raw_args = op["args"]
                    resolved_args = []
                    for a in raw_args:
                        resolved_args.append(self._resolve_expr(a, phase_expr_map))
                    # Cast literal float args to match the kernel's pointer dtype
                    # to avoid ambiguous overloads (e.g., max(half, double))
                    ptr_dtype = self._get_ptr_dtype()
                    if ptr_dtype and ptr_dtype != "float":
                        cast_args = []
                        for ra in resolved_args:
                            # If it looks like a float literal, cast it
                            try:
                                float(ra)
                                cast_args.append(f"({ptr_dtype}){ra}")
                            except (ValueError, TypeError):
                                cast_args.append(ra)
                        resolved_args = cast_args
                    msl_func = self._math_func(math_op)
                    expr = f"{msl_func}({', '.join(resolved_args)})"
                    phase_expr_map[result] = expr
                    body.append(f"{indent}auto {result} = {expr};")

                elif op_type == "where":
                    result = op["result"]
                    cond = self._resolve_expr(op["cond"], phase_expr_map)
                    true_val = self._resolve_expr(op["true_val"], phase_expr_map)
                    false_val = self._resolve_expr(op["false_val"], phase_expr_map)
                    expr = f"({cond} ? {true_val} : {false_val})"
                    phase_expr_map[result] = expr
                    body.append(f"{indent}auto {result} = {expr};")

                elif op_type == "unary":
                    result = op["result"]
                    inp = self._resolve_expr(op["input"], phase_expr_map)
                    if op["op"] == "neg":
                        expr = f"(-{inp})"
                    else:
                        expr = inp
                    phase_expr_map[result] = expr

                elif op_type == "reduce":
                    result = op["result"]
                    input_expr = self._resolve_expr(op["input"], phase_expr_map)
                    if result in reduce_accum_map:
                        accum_var, rtype, _, dtype_str = reduce_accum_map[result]
                        if rtype == "sum":
                            body.append(
                                f"{indent}{accum_var} += {input_expr};"
                            )
                        elif rtype == "max":
                            body.append(
                                f"{indent}{accum_var} = metal::max({accum_var}, "
                                f"({dtype_str}){input_expr});"
                            )
                        elif rtype == "min":
                            body.append(
                                f"{indent}{accum_var} = metal::min({accum_var}, "
                                f"({dtype_str}){input_expr});"
                            )

                elif op_type == "cast":
                    result = op["result"]
                    inp = self._resolve_expr(op["input"], phase_expr_map)
                    to_type = DTYPE_MAP.get(op["to_dtype"], "float")
                    expr = f"(({to_type}){inp})"
                    phase_expr_map[result] = expr

                elif op_type == "zeros":
                    result = op["result"]
                    dtype_str = DTYPE_MAP.get(op.get("dtype", "f32"), "float")
                    phase_expr_map[result] = f"({dtype_str})0.0"

            # Close this phase's loop
            body.append("}")

            # After the loop: finalise the reduce accumulator as a scalar
            if phase_reduce_op:
                result = phase_reduce_op["result"]
                accum_var, rtype, _, dtype_str = reduce_accum_map[result]
                body.append(f"{dtype_str} {result} = {accum_var};")
                # Promote into the cross-phase expr_map so later phases can
                # reference the reduce result directly.
                expr_map[result] = result
                finalised_reduces.add(result)

            # Also promote any non-loop-dependent expressions computed in this
            # phase (e.g. scalar binary ops on reduce results) to the
            # cross-phase map, so they are visible to post-loop stores.
            for op in phase_ops:
                if op["type"] in ("binary", "unary", "math", "cast", "where"):
                    result = op["result"]
                    if result in phase_expr_map:
                        expr_map[result] = phase_expr_map[result]

        # -- Emit deferred post-loop stores ---------------------------------------
        # These stores reference only scalar / reduce values.
        # Build a final expression map for resolving their values.
        post_expr_map: Dict[str, str] = dict(expr_map)
        # Also add ptr_names for pointer resolution in post-loop stores.
        # We need a ptr_decomp for post-loop stores.  Re-derive pointer
        # decompositions using the cross-phase expr_map (without _i, since
        # these stores don't iterate).
        post_ptr_decomp: Dict[str, Tuple[str, str]] = {}
        for op in self.ops:
            if op["type"] == "binary" and op["op"] == "add":
                lhs_name = op["lhs"]
                rhs_name = op["rhs"]
                if lhs_name in ptr_names:
                    rhs = self._resolve_expr(rhs_name, post_expr_map)
                    post_ptr_decomp[op["result"]] = (lhs_name, rhs)
                elif rhs_name in ptr_names:
                    lhs = self._resolve_expr(lhs_name, post_expr_map)
                    post_ptr_decomp[op["result"]] = (rhs_name, lhs)

        for op in post_loop_stores:
            ptr_var = op["ptr"]
            value_expr = self._resolve_expr(op["value"], post_expr_map)
            mask_name = op.get("mask")

            if ptr_var in post_ptr_decomp:
                base, index = post_ptr_decomp[ptr_var]
                access_expr = f"{base}[{index}]"
            else:
                ptr_expr = self._resolve_expr(ptr_var, post_expr_map)
                access_expr = f"{ptr_expr}[0]"

            if mask_name:
                mask_expr = self._resolve_expr(mask_name, post_expr_map)
                body.append(f"if ({mask_expr}) {{")
                body.append(f"    {access_expr} = {value_expr};")
                body.append(f"}}")
            else:
                body.append(f"{access_expr} = {value_expr};")

        return body

    def _generate_scalar_ops(self) -> List[str]:
        """Generate purely scalar operations (no block/vector ops)."""
        body: List[str] = []
        for op in self.ops:
            if op["type"] == "program_id":
                body.append(f"uint {op['result']} = tgid;")
        return body

    def _resolve_name(self, name: str) -> str:
        """Resolve a variable name, replacing constexpr names with values."""
        if name in self.constexprs:
            return str(self.constexprs[name])
        return name

    def _resolve_expr(self, name: str, expr_map: Dict[str, str]) -> str:
        """Resolve a name to its expression, checking expr_map first."""
        if name in expr_map:
            return expr_map[name]
        if name in self.constexprs:
            return str(self.constexprs[name])
        # Try parsing as a number, handle special floats
        try:
            # Preserve integers
            if isinstance(name, int) or (isinstance(name, str) and '.' not in name and name.lstrip('-').isdigit()):
                return str(int(name))
            val = float(name)
            return self._float_to_msl(val)
        except (ValueError, TypeError):
            pass
        return str(name)

    @staticmethod
    def _float_to_msl(val) -> str:
        """Convert a Python float to an MSL-compatible literal."""
        import math
        if math.isinf(val):
            return "INFINITY" if val > 0 else "(-INFINITY)"
        if math.isnan(val):
            return "NAN"
        return str(val)

    def _is_vector(self, name: str) -> bool:
        return name in self._vector_vars

    def _is_used_as_ptr(self, name: str) -> bool:
        """Check if a variable is used as a pointer in a load/store."""
        for op in self.ops:
            if op["type"] in ("load", "store"):
                if op.get("ptr") == name:
                    return True
        return False

    def _is_intermediate(self, name: str) -> bool:
        """Check if a variable is only used as an intermediate in pointer arithmetic."""
        # Check if this result is used as lhs/rhs in another binary op
        # that is itself used as a pointer
        for op in self.ops:
            if op["type"] == "binary":
                if op.get("lhs") == name or op.get("rhs") == name:
                    if self._is_used_as_ptr(op["result"]):
                        return True
                    if self._is_intermediate(op["result"]):
                        return True
        return False

    @staticmethod
    def _binary_op_symbol(op: str) -> str:
        return {
            "add": "+",
            "sub": "-",
            "mul": "*",
            "div": "/",
            "mod": "%",
            "and": "&",
            "or": "|",
            "xor": "^",
        }.get(op, "+")

    @staticmethod
    def _compare_op_symbol(op: str) -> str:
        return {
            "lt": "<",
            "le": "<=",
            "gt": ">",
            "ge": ">=",
            "eq": "==",
            "ne": "!=",
        }.get(op, "<")

    def _get_ptr_dtype(self) -> str:
        """Get the MSL type of the first pointer parameter (e.g., 'float', 'half')."""
        for p in self.param_info:
            if p.get("is_ptr"):
                return DTYPE_MAP.get(p.get("dtype", "f32"), "float")
        return "float"

    @staticmethod
    def _math_func(op: str) -> str:
        return {
            "exp": "metal::exp",
            "log": "metal::log",
            "sqrt": "metal::sqrt",
            "abs": "metal::abs",
            "max": "metal::max",
            "min": "metal::min",
            "sin": "metal::sin",
            "cos": "metal::cos",
            "tanh": "metal::tanh",
        }.get(op, op)


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------

def _infer_param_info(fn, args, kwargs) -> Tuple[List[dict], Dict[str, Any]]:
    """Analyze the kernel function signature and runtime arguments.

    Returns
    -------
    param_info : list of dict
        One entry per parameter: name, is_ptr, dtype, msl_type.
    constexprs : dict
        name -> value for parameters annotated with tl.constexpr.
    """
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())

    param_info: List[dict] = []
    constexprs: Dict[str, Any] = {}

    # Build positional + keyword argument mapping
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    for param in params:
        name = param.name
        value = bound.arguments.get(name)
        annotation = param.annotation

        # Check if this is a constexpr parameter
        is_constexpr = (
            annotation is tl.constexpr
            or (isinstance(annotation, type) and issubclass(annotation, tl.constexpr))
            or (isinstance(annotation, str) and "constexpr" in annotation)
        )

        if is_constexpr:
            constexprs[name] = value
            # Still include in param_info as a scalar for the MSL signature
            param_info.append({
                "name": name,
                "is_ptr": False,
                "dtype": "i32" if isinstance(value, int) else "f32",
                "msl_type": "int" if isinstance(value, int) else "float",
                "value": value,
                "is_constexpr": True,
            })
        elif isinstance(value, np.ndarray):
            ir_dtype = _NP_DTYPE_TO_IR.get(value.dtype, "f32")
            param_info.append({
                "name": name,
                "is_ptr": True,
                "dtype": ir_dtype,
                "msl_type": DTYPE_MAP.get(ir_dtype, "float"),
                "is_constexpr": False,
            })
        elif isinstance(value, (int, float)):
            if isinstance(value, int):
                param_info.append({
                    "name": name,
                    "is_ptr": False,
                    "dtype": "i32",
                    "msl_type": "int",
                    "is_constexpr": False,
                })
            else:
                param_info.append({
                    "name": name,
                    "is_ptr": False,
                    "dtype": "f32",
                    "msl_type": "float",
                    "is_constexpr": False,
                })
        else:
            # Unknown type -- treat as int scalar
            param_info.append({
                "name": name,
                "is_ptr": False,
                "dtype": "i32",
                "msl_type": "int",
                "is_constexpr": False,
            })

    return param_info, constexprs


def trace_kernel(fn, args, kwargs) -> Tuple[List[dict], List[dict], Dict[str, Any]]:
    """Execute the kernel function with tracer values to record operations.

    Parameters
    ----------
    fn : callable
        The kernel function.
    args : tuple
        Positional arguments (numpy arrays, scalars).
    kwargs : dict
        Keyword arguments (constexprs).

    Returns
    -------
    param_info : list of dict
    ops : list of dict
    constexprs : dict
    """
    param_info, constexprs = _infer_param_info(fn, args, kwargs)

    # Reset the tracer state
    _reset_trace()
    _reset_names()

    # Build tracer values for each parameter
    tracer_args = []
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())

    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    for param, pinfo in zip(params, param_info):
        name = param.name
        value = bound.arguments.get(name)

        if pinfo["is_constexpr"]:
            # Pass the actual value so it can be used in arithmetic
            # with tracer values (e.g., pid * BLOCK_SIZE)
            tracer_args.append(value)
        elif pinfo["is_ptr"]:
            tv = TracerValue(name, dtype=pinfo["dtype"], shape=(), is_ptr=True)
            tracer_args.append(tv)
        else:
            tv = TracerValue(name, dtype=pinfo["dtype"], shape=(), is_ptr=False)
            tracer_args.append(tv)

    # Execute the kernel with tracer values
    # Separate into positional and keyword based on original call
    n_positional = len(args)
    tracer_positional = tracer_args[:n_positional]
    tracer_kwargs = {}
    for i in range(n_positional, len(tracer_args)):
        tracer_kwargs[params[i].name] = tracer_args[i]

    fn(*tracer_positional, **tracer_kwargs)

    # Collect the recorded operations
    ops = _get_trace_ops()

    return param_info, ops, constexprs


# ---------------------------------------------------------------------------
# MetalKernel and KernelLauncher
# ---------------------------------------------------------------------------

class MetalKernel:
    """Wraps a Python kernel function for compilation and dispatch on Metal.

    Created by the ``@metal_jit`` decorator. Supports the ``kernel[grid](...)``
    launch syntax.

    Parameters
    ----------
    fn : callable
        The kernel function to compile.
    """

    def __init__(self, fn):
        self.fn = fn
        self.name = fn.__name__
        self._cache: Dict[tuple, Any] = {}  # cache key -> (pipeline, msl_source)

    def __getitem__(self, grid):
        """Enable ``kernel[grid](...)`` syntax.

        Parameters
        ----------
        grid : tuple of int
            Number of threadgroups in each dimension.

        Returns
        -------
        KernelLauncher
        """
        if isinstance(grid, int):
            grid = (grid,)
        return KernelLauncher(self, grid)

    def __repr__(self):
        return f"MetalKernel({self.name!r})"


class KernelLauncher:
    """Handles a single kernel launch with a specific grid configuration.

    Created by ``MetalKernel.__getitem__`` and invoked via ``__call__``.

    Parameters
    ----------
    kernel : MetalKernel
        The kernel to launch.
    grid : tuple of int
        Number of threadgroups in each dimension (1-D, 2-D, or 3-D).
    """

    def __init__(self, kernel: MetalKernel, grid: tuple):
        self.kernel = kernel
        self.grid = grid

    def __call__(self, *args, **kwargs):
        """Compile (if needed) and launch the kernel.

        Positional arguments are numpy arrays (device buffers) and scalars.
        Keyword arguments with ``tl.constexpr`` annotations are compile-time
        constants.

        The results are written back IN-PLACE to the numpy arrays passed
        as arguments.
        """
        import Metal as MetalFramework  # PyObjC

        # 1. Trace the kernel to get IR ops
        param_info, ops, constexprs = trace_kernel(self.kernel.fn, args, kwargs)

        # 2. Build a cache key from constexpr values, grid, and param dtypes
        #    Different input dtypes (e.g. float32 vs float16) produce different
        #    MSL source and require separate compiled pipelines.
        dtype_key = tuple(
            (p["name"], p["dtype"]) for p in param_info if p["is_ptr"]
        )
        cache_key = (self.grid, tuple(sorted(constexprs.items())), dtype_key)

        # 3. Check cache for compiled pipeline
        if cache_key not in self.kernel._cache:
            # Generate MSL source
            gen = MSLGenerator(
                kernel_name=self.kernel.name,
                param_info=[p for p in param_info if not p.get("is_constexpr")],
                ops=ops,
                constexprs=constexprs,
            )
            msl_source = gen.generate()

            # Compile to Metal pipeline
            device = get_metal_device()
            library = compile_metal_source(device, msl_source)
            pipeline = create_compute_pipeline(device, library, self.kernel.name)

            self.kernel._cache[cache_key] = {
                "pipeline": pipeline,
                "msl_source": msl_source,
                "device": device,
            }

        cached = self.kernel._cache[cache_key]
        pipeline = cached["pipeline"]
        device = cached["device"]
        msl_source = cached["msl_source"]

        # 4. Prepare Metal buffers and scalar arguments
        sig = inspect.signature(self.kernel.fn)
        params = list(sig.parameters.values())
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        metal_buffers = []
        scalar_bytes_list = []
        numpy_arrays = []  # (np_array, metal_buffer) pairs for read-back

        # First pass: buffer (pointer) arguments
        for param, pinfo in zip(params, param_info):
            if pinfo.get("is_constexpr"):
                continue
            name = param.name
            value = bound.arguments.get(name)

            if pinfo["is_ptr"]:
                arr = np.ascontiguousarray(value)
                nbytes = arr.nbytes

                # Create shared-mode buffer from numpy data
                buf = device.newBufferWithBytes_length_options_(
                    arr.tobytes(),
                    nbytes,
                    MetalFramework.MTLResourceStorageModeShared,
                )
                if buf is None:
                    raise RuntimeError(
                        f"Failed to create Metal buffer for argument '{name}' "
                        f"({nbytes} bytes)"
                    )
                metal_buffers.append(buf)
                numpy_arrays.append((value, buf, arr.dtype, arr.shape))

        # Second pass: scalar arguments (non-constexpr, non-pointer)
        for param, pinfo in zip(params, param_info):
            if pinfo.get("is_constexpr"):
                continue
            name = param.name
            value = bound.arguments.get(name)

            if not pinfo["is_ptr"]:
                # Pack scalar as bytes for setBytes
                if isinstance(value, int):
                    data = struct.pack("i", value)
                elif isinstance(value, float):
                    data = struct.pack("f", value)
                else:
                    data = struct.pack("i", int(value))

                # Create a small buffer for the scalar (Metal prefers buffer
                # binding for constant arguments)
                buf = device.newBufferWithBytes_length_options_(
                    data,
                    len(data),
                    MetalFramework.MTLResourceStorageModeShared,
                )
                if buf is None:
                    raise RuntimeError(
                        f"Failed to create Metal buffer for scalar '{name}'"
                    )
                metal_buffers.append(buf)

        # 5. Create command queue and dispatch
        command_queue = device.newCommandQueue()
        if command_queue is None:
            raise RuntimeError("Failed to create Metal command queue")

        command_buffer = command_queue.commandBuffer()
        if command_buffer is None:
            raise RuntimeError("Failed to create Metal command buffer")

        encoder = command_buffer.computeCommandEncoder()
        if encoder is None:
            raise RuntimeError("Failed to create Metal compute encoder")

        try:
            encoder.setComputePipelineState_(pipeline)

            # Bind all buffers
            for idx, buf in enumerate(metal_buffers):
                encoder.setBuffer_offset_atIndex_(buf, 0, idx)

            # Grid and threadgroup size
            grid_x = self.grid[0] if len(self.grid) > 0 else 1
            grid_y = self.grid[1] if len(self.grid) > 1 else 1
            grid_z = self.grid[2] if len(self.grid) > 2 else 1

            grid_size = MetalFramework.MTLSizeMake(grid_x, grid_y, grid_z)
            # Each threadgroup runs 1 thread (the loop handles the block)
            tg_size = MetalFramework.MTLSizeMake(1, 1, 1)

            encoder.dispatchThreadgroups_threadsPerThreadgroup_(grid_size, tg_size)
        finally:
            encoder.endEncoding()

        command_buffer.commit()
        command_buffer.waitUntilCompleted()

        # Check for errors
        error = command_buffer.error()
        if error is not None:
            raise RuntimeError(
                f"Metal kernel '{self.kernel.name}' execution failed: "
                f"{error.localizedDescription()}"
            )

        # 6. Read results back into numpy arrays
        for np_arr, mtl_buf, dtype, shape in numpy_arrays:
            nbytes = np_arr.nbytes
            contents = mtl_buf.contents()
            if contents is None:
                continue
            mv = contents.as_buffer(nbytes)
            result = np.frombuffer(mv, dtype=dtype).reshape(shape).copy()
            np.copyto(np_arr, result)


# ---------------------------------------------------------------------------
# The decorator
# ---------------------------------------------------------------------------

def metal_jit(fn):
    """Decorator that compiles a Triton-style kernel to run on Metal.

    Usage::

        @metal_jit
        def my_kernel(a_ptr, b_ptr, c_ptr, N, BLOCK_SIZE: tl.constexpr):
            ...

        my_kernel[grid](a, b, c, N, BLOCK_SIZE=256)

    Parameters
    ----------
    fn : callable
        A Python function written in Triton-style with ``tl`` operations.

    Returns
    -------
    MetalKernel
        A wrapper that supports ``kernel[grid](...)`` launch syntax.
    """
    return MetalKernel(fn)
