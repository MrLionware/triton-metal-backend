"""
MSL (Metal Shading Language) code templates for Triton Metal backend.
These templates are used by the MSL code generator to emit Metal compute kernels.
"""

# Standard MSL includes for compute kernels
MSL_HEADER = """\
#include <metal_stdlib>
using namespace metal;
"""

# Kernel signature template
# {kernel_name}: function name
# {args}: kernel arguments (e.g., "device float* a [[buffer(0)]], ...")
# {thread_attrs}: thread position attributes (e.g., "uint tid [[thread_position_in_grid]]")
# {body}: kernel body
KERNEL_TEMPLATE = """\
{header}

kernel void {kernel_name}(
    {args},
    {thread_attrs}
) {{
{body}
}}
"""

# ─── Thread Indexing ──────────────────────────────────
THREAD_POSITION_IN_GRID = "uint gid [[thread_position_in_grid]]"
THREAD_POSITION_IN_THREADGROUP = "uint lid [[thread_position_in_threadgroup]]"
THREADGROUP_POSITION = "uint tgid [[threadgroup_position_in_grid]]"
THREADS_PER_THREADGROUP = "uint tg_size [[threads_per_threadgroup]]"
THREADS_PER_SIMDGROUP = "uint simd_size [[threads_per_simdgroup]]"
SIMDGROUP_INDEX = "uint simd_idx [[simdgroup_index_in_threadgroup]]"
THREAD_INDEX_IN_SIMDGROUP = "uint simd_lane [[thread_index_in_simdgroup]]"

# ─── Buffer Argument Templates ────────────────────────
def buffer_arg(name: str, dtype: str, index: int, const: bool = False) -> str:
    """Generate a Metal buffer argument declaration."""
    qualifier = "const device" if const else "device"
    return f"{qualifier} {dtype}* {name} [[buffer({index})]]"


def scalar_arg(name: str, dtype: str, index: int) -> str:
    """Generate a scalar argument passed via buffer index."""
    return f"constant {dtype}& {name} [[buffer({index})]]"


# ─── Type Mappings ────────────────────────────────────
DTYPE_MAP = {
    "f32": "float",
    "f16": "half",
    "bf16": "bfloat",    # Metal 3.1+ (macOS 14+)
    "i32": "int",
    "i16": "short",
    "i8": "char",
    "u32": "uint",
    "u16": "ushort",
    "u8": "uchar",
    "i1": "bool",
    "i64": "long",
    "f64": "double",     # Limited support on Apple GPU
}

# ─── Math Function Mappings ───────────────────────────
MATH_FUNC_MAP = {
    "exp": "metal::exp",
    "exp2": "metal::exp2",
    "log": "metal::log",
    "log2": "metal::log2",
    "sqrt": "metal::sqrt",
    "rsqrt": "metal::rsqrt",
    "abs": "metal::abs",
    "sin": "metal::sin",
    "cos": "metal::cos",
    "tanh": "metal::tanh",
    "floor": "metal::floor",
    "ceil": "metal::ceil",
    "round": "metal::rint",
    "fma": "metal::fma",
    "max": "metal::max",
    "min": "metal::min",
    "clamp": "metal::clamp",
}

# ─── Reduction Templates ──────────────────────────────

# SIMD-group (warp-level) reduction using shuffle
SIMD_REDUCE_TEMPLATE = """\
// SIMD-group reduction: {op}
{{
    {dtype} val = {input};
    for (ushort offset = {simd_width} / 2; offset > 0; offset >>= 1) {{
        val = {combine}(val, simd_shuffle_xor(val, offset));
    }}
    {output} = val;
}}
"""

# Threadgroup reduction (across SIMD-groups via threadgroup memory)
THREADGROUP_REDUCE_TEMPLATE = """\
// Threadgroup reduction: {op}
{{
    threadgroup {dtype} shared_reduce[{num_simdgroups}];
    {dtype} val = {input};

    // Step 1: SIMD-group reduce
    for (ushort offset = {simd_width} / 2; offset > 0; offset >>= 1) {{
        val = {combine}(val, simd_shuffle_xor(val, offset));
    }}

    // Step 2: First lane of each SIMD-group writes to shared
    if ({simd_lane_id} == 0) {{
        shared_reduce[{simd_group_id}] = val;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: First SIMD-group reduces across SIMD-groups
    if ({simd_group_id} == 0) {{
        val = ({simd_lane_id} < {num_simdgroups}) ? shared_reduce[{simd_lane_id}] : {identity};
        for (ushort offset = {num_simdgroups_rounded} / 2; offset > 0; offset >>= 1) {{
            val = {combine}(val, simd_shuffle_xor(val, offset));
        }}
    }}
    {output} = val;
}}
"""

# ─── Atomic Operation Mappings ────────────────────────
ATOMIC_OP_MAP = {
    "add": "atomic_fetch_add_explicit",
    "max": "atomic_fetch_max_explicit",
    "min": "atomic_fetch_min_explicit",
    "and": "atomic_fetch_and_explicit",
    "or": "atomic_fetch_or_explicit",
    "xor": "atomic_fetch_xor_explicit",
    "xchg": "atomic_exchange_explicit",
}

# ─── Masked Load/Store Templates ──────────────────────
MASKED_LOAD_TEMPLATE = """\
{dtype} {output} = ({mask}) ? {ptr}[{idx}] : {other};
"""

MASKED_STORE_TEMPLATE = """\
if ({mask}) {{ {ptr}[{idx}] = {value}; }}
"""

# ─── SIMD-Group Matrix Operations (M1+) ──────────────
SIMDGROUP_MATRIX_DECL = "simdgroup_matrix<{dtype}, {rows}, {cols}> {name};"
SIMDGROUP_LOAD = "simdgroup_load({name}, {ptr}, {stride});"
SIMDGROUP_STORE = "simdgroup_store({name}, {ptr}, {stride});"
SIMDGROUP_MMA = "simdgroup_multiply_accumulate({d}, {a}, {b}, {c});"

# ─── Synchronization ─────────────────────────────────
THREADGROUP_BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"
SIMDGROUP_BARRIER = "simdgroup_barrier(mem_flags::mem_none);"


# ─── Helper: Build a complete simple kernel ───────────
def build_elementwise_kernel(
    kernel_name: str,
    output_buffers: list,
    input_buffers: list,
    scalar_params: list,
    body_expr: str,
    dtype: str = "float",
) -> str:
    """Build a complete elementwise MSL kernel.

    Args:
        kernel_name: Name of the kernel function
        output_buffers: List of (name,) for output buffers
        input_buffers: List of (name,) for input buffers
        scalar_params: List of (name, type) for scalar parameters
        body_expr: Expression to compute per-element (use 'gid' as index)
        dtype: Data type string
    """
    args = []
    buf_idx = 0
    for name in output_buffers:
        args.append(buffer_arg(name, dtype, buf_idx))
        buf_idx += 1
    for name in input_buffers:
        args.append(buffer_arg(name, dtype, buf_idx, const=True))
        buf_idx += 1
    for name, stype in scalar_params:
        args.append(scalar_arg(name, stype, buf_idx))
        buf_idx += 1

    return KERNEL_TEMPLATE.format(
        header=MSL_HEADER,
        kernel_name=kernel_name,
        args=",\n    ".join(args),
        thread_attrs=THREAD_POSITION_IN_GRID,
        body=f"    {body_expr}",
    )
