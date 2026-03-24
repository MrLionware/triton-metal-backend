"""
Triton-compatible language module for the Metal backend.

Provides tracer objects that lazily record operations when a kernel function
is executed during the tracing/compilation phase.  The recorded operations
are later lowered to Metal Shading Language (MSL) by the kernel compiler.

Public API mirrors a subset of ``triton.language``:

    program_id, arange, load, store, constexpr,
    maximum, minimum, sum, max, min,
    exp, log, sqrt, abs, where, cdiv, zeros,
    dot, sigmoid, softmax, num_programs
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Global operation recorder -- filled during tracing
# ---------------------------------------------------------------------------
_trace_ops: list = []


def _reset_trace():
    """Clear the global trace operation list (called before each trace)."""
    global _trace_ops
    _trace_ops = []


def _get_trace_ops():
    """Return the current list of traced operations."""
    return list(_trace_ops)


def _record_op(op: dict):
    """Append an operation to the global trace."""
    _trace_ops.append(op)


# ---------------------------------------------------------------------------
# Counter for generating unique variable names
# ---------------------------------------------------------------------------
_var_counter = 0


def _fresh_name(prefix: str = "v") -> str:
    global _var_counter
    _var_counter += 1
    return f"{prefix}_{_var_counter}"


def _reset_names():
    global _var_counter
    _var_counter = 0


# ---------------------------------------------------------------------------
# constexpr marker
# ---------------------------------------------------------------------------

class constexpr:
    """Marker class for compile-time constant kernel parameters.

    Used as a type annotation in kernel signatures to indicate that a
    parameter is a compile-time constant (like BLOCK_SIZE).
    """

    def __init__(self, value=None):
        self.value = value

    def __repr__(self):
        return f"constexpr({self.value!r})"


# ---------------------------------------------------------------------------
# TracerValue -- the core tracer object
# ---------------------------------------------------------------------------

class TracerValue:
    """A symbolic value that records operations during kernel tracing.

    When the kernel function is called with TracerValue arguments, all
    arithmetic, comparison, and other operations are recorded as IR ops
    instead of being evaluated eagerly.

    Attributes
    ----------
    name : str
        Unique variable name for this value in the generated code.
    dtype : str
        Data type string, e.g. ``"f32"``, ``"i32"``.
    shape : tuple
        Shape of the value. ``()`` for scalars, ``(N,)`` for vectors.
    is_ptr : bool
        Whether this value represents a device pointer.
    """

    def __init__(
        self,
        name: str,
        dtype: str = "f32",
        shape: tuple = (),
        is_ptr: bool = False,
    ):
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.is_ptr = is_ptr

    def __repr__(self):
        return f"TracerValue({self.name!r}, dtype={self.dtype!r}, shape={self.shape!r})"

    # -- Arithmetic operators -----------------------------------------------

    def _binop(self, other, op: str) -> TracerValue:
        result_name = _fresh_name("v")
        other_name = other.name if isinstance(other, TracerValue) else str(other)
        result_dtype = self.dtype
        # Determine result shape: broadcast
        result_shape = self.shape
        if isinstance(other, TracerValue) and other.shape:
            result_shape = other.shape if not self.shape else self.shape

        _record_op({
            "type": "binary",
            "op": op,
            "result": result_name,
            "lhs": self.name,
            "rhs": other_name,
            "rhs_is_const": not isinstance(other, TracerValue),
            "dtype": result_dtype,
            "shape": result_shape,
        })
        return TracerValue(result_name, dtype=result_dtype, shape=result_shape)

    def __add__(self, other):
        return self._binop(other, "add")

    def __radd__(self, other):
        return self._binop(other, "add")

    def __sub__(self, other):
        return self._binop(other, "sub")

    def __rsub__(self, other):
        result_name = _fresh_name("v")
        other_name = other.name if isinstance(other, TracerValue) else str(other)
        _record_op({
            "type": "binary",
            "op": "sub",
            "result": result_name,
            "lhs": other_name,
            "rhs": self.name,
            "rhs_is_const": False,
            "dtype": self.dtype,
            "shape": self.shape,
        })
        return TracerValue(result_name, dtype=self.dtype, shape=self.shape)

    def __mul__(self, other):
        return self._binop(other, "mul")

    def __rmul__(self, other):
        return self._binop(other, "mul")

    def __truediv__(self, other):
        return self._binop(other, "div")

    def __rtruediv__(self, other):
        result_name = _fresh_name("v")
        other_name = other.name if isinstance(other, TracerValue) else str(other)
        _record_op({
            "type": "binary",
            "op": "div",
            "result": result_name,
            "lhs": other_name,
            "rhs": self.name,
            "rhs_is_const": False,
            "dtype": self.dtype,
            "shape": self.shape,
        })
        return TracerValue(result_name, dtype=self.dtype, shape=self.shape)

    def __mod__(self, other):
        return self._binop(other, "mod")

    def __neg__(self):
        result_name = _fresh_name("v")
        _record_op({
            "type": "unary",
            "op": "neg",
            "result": result_name,
            "input": self.name,
            "dtype": self.dtype,
            "shape": self.shape,
        })
        return TracerValue(result_name, dtype=self.dtype, shape=self.shape)

    # -- Comparison operators -----------------------------------------------

    def __lt__(self, other):
        return self._cmpop(other, "lt")

    def __le__(self, other):
        return self._cmpop(other, "le")

    def __gt__(self, other):
        return self._cmpop(other, "gt")

    def __ge__(self, other):
        return self._cmpop(other, "ge")

    def __eq__(self, other):
        return self._cmpop(other, "eq")

    def __ne__(self, other):
        return self._cmpop(other, "ne")

    def _cmpop(self, other, op: str) -> TracerValue:
        result_name = _fresh_name("v")
        other_name = other.name if isinstance(other, TracerValue) else str(other)
        result_shape = self.shape
        if isinstance(other, TracerValue) and other.shape:
            result_shape = other.shape if not self.shape else self.shape
        _record_op({
            "type": "compare",
            "op": op,
            "result": result_name,
            "lhs": self.name,
            "rhs": other_name,
            "rhs_is_const": not isinstance(other, TracerValue),
            "dtype": "i1",
            "shape": result_shape,
        })
        return TracerValue(result_name, dtype="i1", shape=result_shape)

    # -- Bitwise operators --------------------------------------------------

    def __and__(self, other):
        return self._binop(other, "and")

    def __or__(self, other):
        return self._binop(other, "or")

    def __xor__(self, other):
        return self._binop(other, "xor")

    # -- Type casting -------------------------------------------------------

    def to(self, dtype: str) -> TracerValue:
        """Cast to a different dtype."""
        result_name = _fresh_name("v")
        _record_op({
            "type": "cast",
            "result": result_name,
            "input": self.name,
            "from_dtype": self.dtype,
            "to_dtype": dtype,
            "shape": self.shape,
        })
        return TracerValue(result_name, dtype=dtype, shape=self.shape)


# ---------------------------------------------------------------------------
# Language functions -- these are the tl.xxx() functions
# ---------------------------------------------------------------------------

def program_id(axis: int) -> TracerValue:
    """Return the program (threadgroup) index along the given axis.

    Equivalent to ``tl.program_id(axis)`` in Triton.
    """
    result_name = _fresh_name("pid")
    _record_op({
        "type": "program_id",
        "result": result_name,
        "axis": axis,
        "dtype": "i32",
        "shape": (),
    })
    return TracerValue(result_name, dtype="i32", shape=())


def num_programs(axis: int) -> TracerValue:
    """Return the number of programs (threadgroups) along the given axis."""
    result_name = _fresh_name("npg")
    _record_op({
        "type": "num_programs",
        "result": result_name,
        "axis": axis,
        "dtype": "i32",
        "shape": (),
    })
    return TracerValue(result_name, dtype="i32", shape=())


def _resolve_int(val):
    """Resolve a value to int if it's a TracerValue wrapping a constexpr."""
    if isinstance(val, TracerValue):
        try:
            return int(val.name)
        except (ValueError, TypeError):
            return val
    if isinstance(val, (int, float)):
        return int(val)
    return val


def arange(start, end) -> TracerValue:
    """Return a 1-D range [start, end).

    Equivalent to ``tl.arange(start, end)`` in Triton.
    """
    start_v = _resolve_int(start)
    end_v = _resolve_int(end)

    if isinstance(start_v, int) and isinstance(end_v, int):
        size = end_v - start_v
    else:
        size = end_v  # fallback

    result_name = _fresh_name("rng")
    _record_op({
        "type": "arange",
        "result": result_name,
        "start": start_v if isinstance(start_v, int) else str(start_v),
        "end": end_v if isinstance(end_v, int) else str(end_v),
        "dtype": "i32",
        "shape": (size,) if isinstance(size, int) else (),
    })
    return TracerValue(result_name, dtype="i32", shape=(size,) if isinstance(size, int) else ())


def load(ptr: TracerValue, mask: Optional[TracerValue] = None, other: Any = 0.0) -> TracerValue:
    """Load from a pointer, optionally masked.

    Equivalent to ``tl.load(ptr, mask=mask, other=other)`` in Triton.
    """
    result_name = _fresh_name("ld")
    # Infer dtype from pointer -- strip pointer-ness
    dtype = ptr.dtype if ptr.dtype != "ptr" else "f32"
    # If ptr was created via pointer arithmetic, inherit its base dtype
    shape = ptr.shape
    mask_name = mask.name if mask is not None else None
    other_val = other.name if isinstance(other, TracerValue) else other
    _record_op({
        "type": "load",
        "result": result_name,
        "ptr": ptr.name,
        "mask": mask_name,
        "other": other_val,
        "dtype": dtype,
        "shape": shape,
    })
    return TracerValue(result_name, dtype=dtype, shape=shape)


def store(ptr: TracerValue, value: TracerValue, mask: Optional[TracerValue] = None) -> None:
    """Store to a pointer, optionally masked.

    Equivalent to ``tl.store(ptr, value, mask=mask)`` in Triton.
    """
    mask_name = mask.name if mask is not None else None
    _record_op({
        "type": "store",
        "ptr": ptr.name,
        "value": value.name,
        "mask": mask_name,
        "dtype": value.dtype,
        "shape": value.shape,
    })


# -- Element-wise math/ops -------------------------------------------------

def maximum(a: TracerValue, b: TracerValue) -> TracerValue:
    """Element-wise maximum."""
    result_name = _fresh_name("v")
    a_name = a.name if isinstance(a, TracerValue) else str(a)
    b_name = b.name if isinstance(b, TracerValue) else str(b)
    shape = a.shape if isinstance(a, TracerValue) else (b.shape if isinstance(b, TracerValue) else ())
    dtype = a.dtype if isinstance(a, TracerValue) else (b.dtype if isinstance(b, TracerValue) else "f32")
    _record_op({
        "type": "math",
        "op": "max",
        "result": result_name,
        "args": [a_name, b_name],
        "dtype": dtype,
        "shape": shape,
    })
    return TracerValue(result_name, dtype=dtype, shape=shape)


def minimum(a: TracerValue, b: TracerValue) -> TracerValue:
    """Element-wise minimum."""
    result_name = _fresh_name("v")
    a_name = a.name if isinstance(a, TracerValue) else str(a)
    b_name = b.name if isinstance(b, TracerValue) else str(b)
    shape = a.shape if isinstance(a, TracerValue) else (b.shape if isinstance(b, TracerValue) else ())
    dtype = a.dtype if isinstance(a, TracerValue) else (b.dtype if isinstance(b, TracerValue) else "f32")
    _record_op({
        "type": "math",
        "op": "min",
        "result": result_name,
        "args": [a_name, b_name],
        "dtype": dtype,
        "shape": shape,
    })
    return TracerValue(result_name, dtype=dtype, shape=shape)


def _unary_math(x: TracerValue, op: str) -> TracerValue:
    """Helper for unary math functions."""
    result_name = _fresh_name("v")
    _record_op({
        "type": "math",
        "op": op,
        "result": result_name,
        "args": [x.name],
        "dtype": x.dtype,
        "shape": x.shape,
    })
    return TracerValue(result_name, dtype=x.dtype, shape=x.shape)


def exp(x: TracerValue) -> TracerValue:
    """Element-wise exponential."""
    return _unary_math(x, "exp")


def log(x: TracerValue) -> TracerValue:
    """Element-wise natural logarithm."""
    return _unary_math(x, "log")


def sqrt(x: TracerValue) -> TracerValue:
    """Element-wise square root."""
    return _unary_math(x, "sqrt")


def abs(x: TracerValue) -> TracerValue:
    """Element-wise absolute value."""
    return _unary_math(x, "abs")


# -- Reductions ------------------------------------------------------------

def sum(input: TracerValue, axis: int = 0) -> TracerValue:
    """Reduce-sum along an axis."""
    result_name = _fresh_name("red")
    _record_op({
        "type": "reduce",
        "op": "sum",
        "result": result_name,
        "input": input.name,
        "axis": axis,
        "dtype": input.dtype,
        "shape": (),
    })
    return TracerValue(result_name, dtype=input.dtype, shape=())


def max(input: TracerValue, axis: int = 0) -> TracerValue:
    """Reduce-max along an axis."""
    result_name = _fresh_name("red")
    _record_op({
        "type": "reduce",
        "op": "max",
        "result": result_name,
        "input": input.name,
        "axis": axis,
        "dtype": input.dtype,
        "shape": (),
    })
    return TracerValue(result_name, dtype=input.dtype, shape=())


def min(input: TracerValue, axis: int = 0) -> TracerValue:
    """Reduce-min along an axis."""
    result_name = _fresh_name("red")
    _record_op({
        "type": "reduce",
        "op": "min",
        "result": result_name,
        "input": input.name,
        "axis": axis,
        "dtype": input.dtype,
        "shape": (),
    })
    return TracerValue(result_name, dtype=input.dtype, shape=())


# -- Misc ------------------------------------------------------------------

def where(cond: TracerValue, x, y) -> TracerValue:
    """Element-wise select: ``cond ? x : y``."""
    result_name = _fresh_name("v")
    x_name = x.name if isinstance(x, TracerValue) else str(x)
    y_name = y.name if isinstance(y, TracerValue) else str(y)
    dtype = x.dtype if isinstance(x, TracerValue) else (y.dtype if isinstance(y, TracerValue) else "f32")
    shape = cond.shape
    _record_op({
        "type": "where",
        "result": result_name,
        "cond": cond.name,
        "true_val": x_name,
        "false_val": y_name,
        "dtype": dtype,
        "shape": shape,
    })
    return TracerValue(result_name, dtype=dtype, shape=shape)


def cdiv(a, b) -> int:
    """Ceiling division.

    Unlike other functions, this evaluates eagerly since it is typically
    used at the host level (e.g. for grid calculations).
    """
    if isinstance(a, int) and isinstance(b, int):
        return (a + b - 1) // b
    # Tracer version
    if isinstance(a, TracerValue) or isinstance(b, TracerValue):
        a_tv = a if isinstance(a, TracerValue) else TracerValue(str(a), dtype="i32")
        b_tv = b if isinstance(b, TracerValue) else TracerValue(str(b), dtype="i32")
        # (a + b - 1) / b
        return (a_tv + b_tv - TracerValue("1", dtype="i32")) / b_tv
    return (a + b - 1) // b


def zeros(shape, dtype="f32") -> TracerValue:
    """Return a zero-filled tensor (tracer)."""
    if isinstance(shape, int):
        shape = (shape,)
    result_name = _fresh_name("z")
    _record_op({
        "type": "zeros",
        "result": result_name,
        "value_shape": shape,
        "dtype": dtype,
    })
    return TracerValue(result_name, dtype=dtype, shape=shape)


def dot(a: TracerValue, b: TracerValue) -> TracerValue:
    """Matrix multiply two 2-D tensors."""
    result_name = _fresh_name("dot")
    _record_op({
        "type": "dot",
        "result": result_name,
        "lhs": a.name,
        "rhs": b.name,
        "dtype": a.dtype,
        "shape": (),  # simplified
    })
    return TracerValue(result_name, dtype=a.dtype, shape=())


# -- Data types (for user-facing dtype references like tl.float32) ----------

float16 = "f16"
float32 = "f32"
bfloat16 = "bf16"
int8 = "i8"
int16 = "i16"
int32 = "i32"
int64 = "i64"
uint8 = "u8"
uint16 = "u16"
uint32 = "u32"


# ---------------------------------------------------------------------------
# Re-exports for star-import convenience
# ---------------------------------------------------------------------------
__all__ = [
    "constexpr",
    "TracerValue",
    "program_id",
    "num_programs",
    "arange",
    "load",
    "store",
    "maximum",
    "minimum",
    "exp",
    "log",
    "sqrt",
    "abs",
    "sum",
    "max",
    "min",
    "where",
    "cdiv",
    "zeros",
    "dot",
    "float16",
    "float32",
    "bfloat16",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
]
