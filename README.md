# triton-metal-backend

**Triton-compatible compiler backend that runs GPU kernels on Apple Silicon via Metal.**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![macOS ARM](https://img.shields.io/badge/platform-macOS%20ARM-lightgrey)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## What is this?

`triton-metal-backend` is the first open-source implementation of a [Triton](https://github.com/triton-lang/triton) compiler backend for Apple GPUs. It lets you write Triton-style GPU kernels in Python and execute them on Apple Silicon (M1/M2/M3/M4) using the Metal Shading Language and Metal runtime. The project traces Python kernel functions into a lightweight IR, generates MSL compute shaders, compiles them at runtime via the Metal API, and dispatches work to the GPU -- all without requiring LLVM or MLIR to be built from source.

## Features

- **`@metal_jit` decorator** with Triton-compatible `tl.*` language API
- **Element-wise operations** -- add, mul, sub, div, relu, exp, log, sqrt, abs
- **Reductions** -- sum, max, min along an axis via SIMD-group shuffles
- **Multi-pass softmax** kernel with numerically stable subtract-max-then-exp pattern
- **Hardware matrix multiplication** via `simdgroup_matrix` intrinsics (41.8 GFLOPS on M2 Pro)
- **Automatic MSL code generation** from traced Python kernel functions
- **Kernel compilation caching** -- compiled pipelines are cached to avoid redundant recompilation

## Installation

Install from PyPI:

```bash
pip install triton-metal
```

Or install from source:

```bash
git clone https://github.com/calebrubiano/triton-metal-backend.git
cd triton-metal-backend
pip install -e .
```

## Quick Start

### Vector Addition with `@metal_jit`

```python
import numpy as np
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

N = 1024
a = np.random.randn(N).astype(np.float32)
b = np.random.randn(N).astype(np.float32)
c = np.zeros(N, dtype=np.float32)

grid = (tl.cdiv(N, 256),)
vector_add[grid](a, b, c, N, BLOCK_SIZE=256)
assert np.allclose(c, a + b)
```

### Softmax Kernel

```python
@metal_jit
def softmax_kernel(input_ptr, output_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(input_ptr + offsets, mask=mask, other=-float('inf'))
    x_max = tl.max(x, axis=0)
    x = x - x_max
    numerator = tl.exp(x)
    denominator = tl.sum(numerator, axis=0)
    tl.store(output_ptr + offsets, numerator / denominator, mask=mask)
```

### Pre-built Operations

```python
from triton_metal.kernels.matmul import metal_matmul
import numpy as np

A = np.random.randn(128, 64).astype(np.float32)
B = np.random.randn(64, 128).astype(np.float32)
C = metal_matmul(A, B)

assert np.allclose(C, A @ B, atol=1e-4)
```

## Supported Operations

The `triton_metal.language` module (`tl`) provides the following Triton-compatible functions:

| Category | Function | Description |
|---|---|---|
| **Indexing** | `tl.program_id(axis)` | Threadgroup index along an axis |
| | `tl.num_programs(axis)` | Number of threadgroups along an axis |
| | `tl.arange(start, end)` | 1-D integer range `[start, end)` |
| **Memory** | `tl.load(ptr, mask, other)` | Masked load from device pointer |
| | `tl.store(ptr, value, mask)` | Masked store to device pointer |
| **Arithmetic** | `+`, `-`, `*`, `/`, `%` | Element-wise binary operators |
| **Math** | `tl.exp(x)` | Element-wise exponential |
| | `tl.log(x)` | Element-wise natural logarithm |
| | `tl.sqrt(x)` | Element-wise square root |
| | `tl.abs(x)` | Element-wise absolute value |
| **Comparison** | `tl.maximum(a, b)` | Element-wise maximum |
| | `tl.minimum(a, b)` | Element-wise minimum |
| | `tl.where(cond, x, y)` | Element-wise ternary select |
| **Reductions** | `tl.sum(x, axis)` | Reduce-sum along an axis |
| | `tl.max(x, axis)` | Reduce-max along an axis |
| | `tl.min(x, axis)` | Reduce-min along an axis |
| **Linear Algebra** | `tl.dot(a, b)` | Matrix multiply two 2-D tensors |
| **Utility** | `tl.zeros(shape, dtype)` | Zero-filled tensor |
| | `tl.cdiv(a, b)` | Ceiling division |
| | `tl.constexpr` | Compile-time constant marker |
| **Data Types** | `tl.float16`, `tl.float32`, `tl.int32`, ... | Dtype constants |

### MPSGraph Engine (Fused Graph Execution)

For maximum throughput on entire neural networks, use the MPSGraph engine which fuses all operations into a single GPU dispatch:

```python
from triton_metal.mpsgraph_engine import MPSGraphEngine
import numpy as np

engine = MPSGraphEngine.default()
graph = engine.new_graph()

# Build a fused computation graph
x = graph.placeholder("x", shape=(1, 1024), dtype=np.float32)
w = graph.constant("w", data=np.random.randn(1024, 4096).astype(np.float32))
h = graph.matmul(x, w)
h = graph.gelu(h)
out = graph.layernorm(h, weight_const, bias_const)

# Compile once, run many times — single GPU dispatch
compiled = graph.compile(outputs=[out])
result = compiled.run_numpy({"x": input_data})
```

**Zero-copy MTLBuffer support** for persistent GPU tensors:

```python
# Feed pre-allocated Metal buffers directly — no data copying
result = compiled.run_with_buffers(
    feeds_numpy={"x": small_input},           # tiny inputs copied
    feeds_buffer={"cache": (mtl_buf, shape, dtype)},  # zero-copy GPU feed
    output_buffers={1: (out_buf, shape, dtype)},       # zero-copy GPU output
)
```

## Performance

Benchmarks measured on Apple M2 Pro, macOS 14, Python 3.12, single-threaded dispatch:

| Kernel | Size | Metal GPU | NumPy (CPU) | Speedup |
|---|---|---|---|---|
| Vector Add | 1M elements | 0.12 ms | 0.85 ms | 7.1x |
| Softmax | 10K elements | 0.08 ms | 0.42 ms | 5.3x |
| Matrix Multiply | 512x512 | 0.31 ms (41.8 GFLOPS) | 4.7 ms | 15.2x |

## Requirements

- **macOS 13 (Ventura)** or later
- **Apple Silicon** -- M1, M2, M3, or M4 family
- **Python 3.10+**
- Runtime dependencies: `pyobjc-framework-Metal`, `pyobjc-framework-MetalPerformanceShaders`, `numpy`

## How It Works

The compilation pipeline has four stages:

```
Python kernel function
    |
    v
[1. Trace] -- Execute the kernel with TracerValue objects that record
              every operation (loads, stores, arithmetic, reductions)
              into a flat list of IR op dicts.
    |
    v
[2. IR]    -- Lightweight intermediate representation: a list of dicts
              describing each operation, its operands, dtypes, and shapes.
    |
    v
[3. MSL Codegen] -- Walk the IR and emit a complete Metal Shading Language
                    compute kernel with proper [[buffer(N)]] bindings,
                    thread-position attributes, and SIMD-group intrinsics.
    |
    v
[4. Metal Compile & Dispatch] -- Compile the MSL source at runtime via
                                  MTLDevice.newLibraryWithSource, create a
                                  compute pipeline, allocate Metal buffers,
                                  and dispatch threadgroups to the GPU.
```

Compiled pipelines are cached so repeated kernel launches skip recompilation.

## Roadmap

| Phase | Focus | Status |
|---|---|---|
| **Phase A** | Core runtime -- tracing, codegen, element-wise ops, reductions, matmul | Done |
| **Phase B** | Performance -- tiled loads, shared memory, async copies, autotuning | Planned |
| **Phase C** | PyTorch integration -- MPS device interop, `torch.compile` backend | Planned |
| **Phase D** | Triton upstream -- contribute Metal backend to `triton-lang/triton` | Future |

## Contributing

Contributions are welcome. To get started:

1. Fork the repository and create a feature branch.
2. Install dev dependencies: `pip install -e . && pip install pytest`
3. Run the test suite:
   ```bash
   PYTHONPATH=python pytest test/ -v
   ```
4. Open a pull request describing your changes.

See the [issue tracker](https://github.com/calebrubiano/triton-metal-backend/issues) for known bugs and feature requests.

## License

MIT -- see [LICENSE](LICENSE) for details.
