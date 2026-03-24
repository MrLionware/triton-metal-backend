#!/usr/bin/env python3
"""Comprehensive benchmark suite for triton-metal.

Compares triton-metal GPU kernels against NumPy (CPU) and optionally MLX (GPU)
for all key operations: vector_add, softmax, matmul, relu, and flash attention.

Usage:
    python benchmarks/benchmark_all.py

Results are printed as formatted tables and saved to benchmarks/results.json.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Ensure triton_metal is importable from the repo checkout
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "python"))

from triton_metal.ops import vector_add, softmax, relu, matmul  # noqa: E402

# ---------------------------------------------------------------------------
# Optional: MLX
# ---------------------------------------------------------------------------
HAS_MLX = False
try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Optional: SciPy softmax
# ---------------------------------------------------------------------------
HAS_SCIPY = False
try:
    from scipy.special import softmax as scipy_softmax

    HAS_SCIPY = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Hardware detection
# ---------------------------------------------------------------------------

def _get_hardware_info() -> str:
    """Return a human-readable hardware summary string."""
    chip = "Unknown Apple Silicon"
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        pass

    # On Apple Silicon the brand string is typically "Apple M2 Pro" etc.
    # If sysctl gives the x86 field, fall back to uname.
    if "Apple" not in chip:
        chip = platform.processor() or "Unknown"

    mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    mem_gb = mem_bytes / (1024 ** 3)

    return f"{chip}, {mem_gb:.0f}GB"


# ---------------------------------------------------------------------------
# Benchmarking helpers
# ---------------------------------------------------------------------------

def bench(fn, *args, warmup: int = 3, repeat: int = 10) -> float:
    """Benchmark *fn(*args)* and return the **median** wall-clock time in seconds."""
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times.sort()
    return times[len(times) // 2]


def _fmt_speedup(metal_ms: float, ref_ms: float) -> str:
    """Format a speedup ratio string."""
    if metal_ms == 0:
        return "inf"
    ratio = ref_ms / metal_ms
    return f"{ratio:.2f}x"


def _bandwidth_gbs(nbytes: int, time_s: float) -> float:
    """Effective bandwidth in GB/s."""
    if time_s == 0:
        return float("inf")
    return nbytes / time_s / 1e9


def _gflops(flops: float, time_s: float) -> float:
    """GFLOPS from raw flop count and time."""
    if time_s == 0:
        return float("inf")
    return flops / time_s / 1e9


def _tflops(flops: float, time_s: float) -> float:
    """TFLOPS from raw flop count and time."""
    if time_s == 0:
        return float("inf")
    return flops / time_s / 1e12


# ---------------------------------------------------------------------------
# Individual benchmarks
# ---------------------------------------------------------------------------

def bench_vector_add() -> list[dict]:
    """Benchmark vector_add for various sizes."""
    sizes = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
    results = []
    for n in sizes:
        a = np.random.randn(n).astype(np.float32)
        b = np.random.randn(n).astype(np.float32)

        # Total bytes moved: read a + read b + write out = 3 * n * 4
        total_bytes = 3 * n * 4

        t_metal = bench(vector_add, a, b)
        t_numpy = bench(np.add, a, b)

        bw_metal = _bandwidth_gbs(total_bytes, t_metal)
        bw_numpy = _bandwidth_gbs(total_bytes, t_numpy)

        results.append({
            "size": n,
            "metal_ms": t_metal * 1e3,
            "numpy_ms": t_numpy * 1e3,
            "speedup": t_numpy / t_metal if t_metal > 0 else float("inf"),
            "metal_gbs": bw_metal,
            "numpy_gbs": bw_numpy,
        })
    return results


def bench_softmax() -> list[dict]:
    """Benchmark softmax for various row lengths."""
    sizes = [256, 1024, 4096, 16384]
    results = []
    for n in sizes:
        x = np.random.randn(n).astype(np.float32)
        # Bytes: read x + write out = 2 * n * 4
        total_bytes = 2 * n * 4

        t_metal = bench(softmax, x)

        # Reference: SciPy if available, else manual NumPy
        if HAS_SCIPY:
            t_ref = bench(scipy_softmax, x)
            ref_label = "SciPy"
        else:
            def _np_softmax(arr):
                e = np.exp(arr - np.max(arr))
                return e / e.sum()

            t_ref = bench(_np_softmax, x)
            ref_label = "NumPy"

        bw_metal = _bandwidth_gbs(total_bytes, t_metal)
        bw_ref = _bandwidth_gbs(total_bytes, t_ref)

        results.append({
            "size": n,
            "metal_ms": t_metal * 1e3,
            "ref_ms": t_ref * 1e3,
            "ref_label": ref_label,
            "speedup": t_ref / t_metal if t_metal > 0 else float("inf"),
            "metal_gbs": bw_metal,
            "ref_gbs": bw_ref,
        })
    return results


def bench_matmul() -> list[dict]:
    """Benchmark matrix multiplication at various square sizes."""
    sizes = [64, 128, 256, 512, 1024]
    results = []
    for n in sizes:
        a = np.random.randn(n, n).astype(np.float32)
        b = np.random.randn(n, n).astype(np.float32)

        flops = 2.0 * n * n * n  # 2*M*N*K

        t_metal = bench(matmul, a, b)
        t_numpy = bench(np.matmul, a, b)

        gf_metal = _gflops(flops, t_metal)
        gf_numpy = _gflops(flops, t_numpy)

        row: dict = {
            "size": f"{n}x{n}",
            "metal_ms": t_metal * 1e3,
            "numpy_ms": t_numpy * 1e3,
            "metal_gflops": gf_metal,
            "numpy_gflops": gf_numpy,
        }

        # Optional: MLX matmul
        if HAS_MLX:
            a_mx = mx.array(a)
            b_mx = mx.array(b)

            def _mlx_matmul(_a, _b):
                c = mx.matmul(_a, _b)
                mx.eval(c)
                return c

            t_mlx = bench(_mlx_matmul, a_mx, b_mx)
            gf_mlx = _gflops(flops, t_mlx)
            row["mlx_ms"] = t_mlx * 1e3
            row["mlx_gflops"] = gf_mlx

        results.append(row)
    return results


def bench_relu() -> list[dict]:
    """Benchmark ReLU for various sizes."""
    sizes = [1_000, 100_000, 1_000_000]
    results = []
    for n in sizes:
        x = np.random.randn(n).astype(np.float32)
        # Bytes: read x + write out = 2 * n * 4
        total_bytes = 2 * n * 4

        t_metal = bench(relu, x)
        t_numpy = bench(np.maximum, x, 0)

        bw_metal = _bandwidth_gbs(total_bytes, t_metal)
        bw_numpy = _bandwidth_gbs(total_bytes, t_numpy)

        results.append({
            "size": n,
            "metal_ms": t_metal * 1e3,
            "numpy_ms": t_numpy * 1e3,
            "speedup": t_numpy / t_metal if t_metal > 0 else float("inf"),
            "metal_gbs": bw_metal,
            "numpy_gbs": bw_numpy,
        })
    return results


def bench_flash_attention() -> list[dict]:
    """Benchmark flash attention if available, else reference attention only.

    Uses a naive reference implementation: softmax(Q @ K^T / sqrt(d)) @ V
    compared against triton-metal's flash_attention kernel (if it exists).
    """
    configs = [
        {"N": 64, "d": 32},
        {"N": 128, "d": 64},
        {"N": 256, "d": 64},
    ]

    # Try to import flash attention from triton-metal
    has_metal_attn = False
    metal_attn_fn = None
    try:
        from triton_metal.ops import flash_attention  # type: ignore[attr-defined]
        metal_attn_fn = flash_attention
        has_metal_attn = True
    except (ImportError, AttributeError):
        pass

    def _ref_attention(Q, K, V):
        """Reference scaled dot-product attention on CPU (NumPy)."""
        d = Q.shape[-1]
        scores = Q @ K.T / np.sqrt(d).astype(np.float32)
        # Numerically stable softmax
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        return attn_weights @ V

    results = []
    for cfg in configs:
        N, d = cfg["N"], cfg["d"]
        Q = np.random.randn(N, d).astype(np.float32)
        K = np.random.randn(N, d).astype(np.float32)
        V = np.random.randn(N, d).astype(np.float32)

        # FLOPs for attention: Q@K^T is 2*N*N*d, softmax is ~5*N*N,
        # attn@V is 2*N*N*d. Total approx 4*N*N*d + 5*N*N
        flops = 4.0 * N * N * d + 5.0 * N * N

        t_ref = bench(_ref_attention, Q, K, V)

        row: dict = {
            "config": f"N={N} d={d}",
            "ref_ms": t_ref * 1e3,
            "ref_tflops": _tflops(flops, t_ref),
        }

        if has_metal_attn and metal_attn_fn is not None:
            t_metal = bench(metal_attn_fn, Q, K, V)
            row["metal_ms"] = t_metal * 1e3
            row["metal_tflops"] = _tflops(flops, t_metal)
            row["speedup"] = t_ref / t_metal if t_metal > 0 else float("inf")

        results.append(row)
    return results


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------

def _fmt(val, width=10) -> str:
    """Format a value right-justified in *width* chars."""
    if isinstance(val, float):
        if val >= 1000:
            s = f"{val:,.1f}"
        elif val >= 10:
            s = f"{val:.1f}"
        elif val >= 1:
            s = f"{val:.2f}"
        else:
            s = f"{val:.4f}"
    else:
        s = f"{val:,}" if isinstance(val, int) else str(val)
    return s.rjust(width)


def print_header(hw_info: str) -> None:
    w = 60
    print("=" * w)
    print("  triton-metal Benchmark Suite".center(w))
    print(f"  Hardware: {hw_info}".center(w))
    print("=" * w)
    print()


def print_vector_add(results: list[dict]) -> None:
    print("Vector Add:")
    hdr = (
        f"  {'Size':>12} | {'Metal (ms)':>10} | {'NumPy (ms)':>10} "
        f"| {'Speedup':>8} | {'Metal GB/s':>10} | {'NumPy GB/s':>10}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in results:
        print(
            f"  {r['size']:>12,} |{_fmt(r['metal_ms'])} |{_fmt(r['numpy_ms'])} "
            f"|{_fmt(_fmt_speedup(r['metal_ms'], r['numpy_ms']), 8)} "
            f"|{_fmt(r['metal_gbs'])} |{_fmt(r['numpy_gbs'])}"
        )
    print()


def print_softmax(results: list[dict]) -> None:
    ref_label = results[0]["ref_label"] if results else "Ref"
    print("Softmax:")
    hdr = (
        f"  {'Size':>12} | {'Metal (ms)':>10} | {ref_label + ' (ms)':>10} "
        f"| {'Speedup':>8} | {'Metal GB/s':>10} | {ref_label + ' GB/s':>10}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in results:
        print(
            f"  {r['size']:>12,} |{_fmt(r['metal_ms'])} |{_fmt(r['ref_ms'])} "
            f"|{_fmt(_fmt_speedup(r['metal_ms'], r['ref_ms']), 8)} "
            f"|{_fmt(r['metal_gbs'])} |{_fmt(r['ref_gbs'])}"
        )
    print()


def print_matmul(results: list[dict]) -> None:
    has_mlx = any("mlx_gflops" in r for r in results)
    print("Matrix Multiply (GFLOPS):")
    if has_mlx:
        hdr = (
            f"  {'Size':>10} | {'Metal (ms)':>10} | {'NumPy (ms)':>10} "
            f"| {'MLX (ms)':>10} | {'Metal':>8} | {'NumPy':>8} | {'MLX':>8}"
        )
    else:
        hdr = (
            f"  {'Size':>10} | {'Metal (ms)':>10} | {'NumPy (ms)':>10} "
            f"| {'Metal':>8} | {'NumPy':>8}"
        )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in results:
        if has_mlx:
            mlx_ms = r.get("mlx_ms", 0)
            mlx_gf = r.get("mlx_gflops", 0)
            print(
                f"  {r['size']:>10} |{_fmt(r['metal_ms'])} |{_fmt(r['numpy_ms'])} "
                f"|{_fmt(mlx_ms)} |{_fmt(r['metal_gflops'], 8)} "
                f"|{_fmt(r['numpy_gflops'], 8)} |{_fmt(mlx_gf, 8)}"
            )
        else:
            print(
                f"  {r['size']:>10} |{_fmt(r['metal_ms'])} |{_fmt(r['numpy_ms'])} "
                f"|{_fmt(r['metal_gflops'], 8)} |{_fmt(r['numpy_gflops'], 8)}"
            )
    print()


def print_relu(results: list[dict]) -> None:
    print("ReLU:")
    hdr = (
        f"  {'Size':>12} | {'Metal (ms)':>10} | {'NumPy (ms)':>10} "
        f"| {'Speedup':>8} | {'Metal GB/s':>10} | {'NumPy GB/s':>10}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in results:
        print(
            f"  {r['size']:>12,} |{_fmt(r['metal_ms'])} |{_fmt(r['numpy_ms'])} "
            f"|{_fmt(_fmt_speedup(r['metal_ms'], r['numpy_ms']), 8)} "
            f"|{_fmt(r['metal_gbs'])} |{_fmt(r['numpy_gbs'])}"
        )
    print()


def print_flash_attention(results: list[dict]) -> None:
    has_metal = any("metal_tflops" in r for r in results)
    if has_metal:
        print("Flash Attention (TFLOPS):")
        hdr = (
            f"  {'Config':>14} | {'Metal (ms)':>10} | {'Ref (ms)':>10} "
            f"| {'Speedup':>8} | {'Metal':>8} | {'Ref':>8}"
        )
    else:
        print("Flash Attention -- reference only (no Metal kernel available):")
        hdr = f"  {'Config':>14} | {'Ref (ms)':>10} | {'Ref TFLOPS':>12}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in results:
        if has_metal:
            print(
                f"  {r['config']:>14} |{_fmt(r.get('metal_ms', 0))} "
                f"|{_fmt(r['ref_ms'])} "
                f"|{_fmt(_fmt_speedup(r.get('metal_ms', 1), r['ref_ms']), 8)} "
                f"|{_fmt(r.get('metal_tflops', 0), 8)} |{_fmt(r['ref_tflops'], 8)}"
            )
        else:
            print(
                f"  {r['config']:>14} |{_fmt(r['ref_ms'])} "
                f"|{_fmt(r['ref_tflops'], 12)}"
            )
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    hw_info = _get_hardware_info()
    print_header(hw_info)

    all_results: dict[str, list[dict]] = {}

    # -- Vector Add --------------------------------------------------------
    print("Running vector_add benchmarks ...")
    vadd_results = bench_vector_add()
    all_results["vector_add"] = vadd_results
    print_vector_add(vadd_results)

    # -- Softmax -----------------------------------------------------------
    print("Running softmax benchmarks ...")
    sm_results = bench_softmax()
    all_results["softmax"] = sm_results
    print_softmax(sm_results)

    # -- Matrix Multiply ---------------------------------------------------
    print("Running matmul benchmarks ...")
    mm_results = bench_matmul()
    all_results["matmul"] = mm_results
    print_matmul(mm_results)

    # -- ReLU --------------------------------------------------------------
    print("Running relu benchmarks ...")
    relu_results = bench_relu()
    all_results["relu"] = relu_results
    print_relu(relu_results)

    # -- Flash Attention ---------------------------------------------------
    print("Running flash attention benchmarks (reference) ...")
    attn_results = bench_flash_attention()
    all_results["flash_attention"] = attn_results
    print_flash_attention(attn_results)

    # -- Summary -----------------------------------------------------------
    print("=" * 60)
    print("  MLX available: ", "Yes" if HAS_MLX else "No (install mlx to compare)")
    print("  SciPy available:", "Yes" if HAS_SCIPY else "No (using NumPy softmax)")
    print("=" * 60)

    # -- Save results to JSON ----------------------------------------------
    results_path = Path(__file__).resolve().parent / "results.json"
    # Convert any non-serializable values
    def _sanitize(obj):
        if isinstance(obj, float):
            if obj == float("inf"):
                return "inf"
            if obj == float("-inf"):
                return "-inf"
            if obj != obj:  # NaN
                return "NaN"
        return obj

    sanitized = {}
    for section, rows in all_results.items():
        sanitized[section] = [
            {k: _sanitize(v) for k, v in row.items()} for row in rows
        ]

    with open(results_path, "w") as f:
        json.dump(
            {
                "hardware": hw_info,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "benchmarks": sanitized,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
