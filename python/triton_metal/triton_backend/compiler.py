"""
Triton-compatible Metal backend compiler.

When Triton is available (built from source), this inherits from BaseBackend.
When Triton is not available, it provides a compatible standalone interface.
"""
import hashlib
from dataclasses import dataclass
from typing import Dict

# Try to import Triton's base classes; fall back to standalone
try:
    from triton.backends.compiler import BaseBackend, GPUTarget
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False
    from ..compiler import GPUTarget  # our own GPUTarget

    class BaseBackend:
        """Standalone base when Triton is not installed."""
        def __init__(self, target):
            self.target = target


@dataclass
class MetalOptions:
    num_warps: int = 4
    num_stages: int = 1
    threads_per_warp: int = 32
    debug: bool = False
    arch: str = "apple-m2"

    def __post_init__(self):
        assert 1 <= self.num_warps <= 32
        assert self.threads_per_warp == 32  # Fixed on Apple Silicon


class MetalBackend(BaseBackend):
    """Triton compiler backend targeting Apple Metal GPUs.

    Compilation pipeline:
        TTIR (Triton IR)
        -> TTGIR (TritonGPU IR with Metal layout config)
        -> MSL (Metal Shading Language source)
        -> metallib (compiled Metal library)

    When running with full Triton MLIR:
        The TTIR/TTGIR stages use Triton's MLIR passes.
        The MSL stage walks the lowered IR and emits MSL.
        The metallib stage compiles via MTLDevice.

    When running standalone:
        Uses @metal_jit tracer -> MSL codegen -> Metal compile.
    """

    @staticmethod
    def supports_target(target) -> bool:
        if isinstance(target, GPUTarget):
            return target.backend == "metal"
        if hasattr(target, 'backend'):
            return target.backend == "metal"
        return False

    def __init__(self, target):
        super().__init__(target)
        self._arch = target.arch if hasattr(target, 'arch') else "apple-m2"

    def hash(self) -> str:
        key = f"metal-{self._arch}-v1"
        return hashlib.sha256(key.encode()).hexdigest()

    def parse_options(self, options: dict) -> MetalOptions:
        valid = {f.name for f in MetalOptions.__dataclass_fields__.values()}
        filtered = {k: v for k, v in options.items() if k in valid}
        return MetalOptions(**filtered)

    def add_stages(self, stages: dict, options) -> None:
        stages["ttir"] = lambda src, metadata: self._make_ttir(src, metadata, options)
        stages["ttgir"] = lambda src, metadata: self._make_ttgir(src, metadata, options)
        stages["msl"] = lambda src, metadata: self._make_msl(src, metadata, options)
        stages["metallib"] = lambda src, metadata: self._make_metallib(src, metadata, options)

    def load_dialects(self, context) -> None:
        # No custom MLIR dialects yet (Phase D future work)
        pass

    def get_module_map(self) -> Dict:
        return {}

    # --- Pipeline stages ---------------------------------------------------

    def _make_ttir(self, src, metadata, options):
        """Apply standard TTIR optimization passes.

        With full Triton: runs MLIR inlining, canonicalization, CSE.
        Standalone: returns src unchanged (tracer handles this).
        """
        if _HAS_TRITON:
            try:
                from triton.compiler import optimize_ttir
                return optimize_ttir(src, metadata)
            except ImportError:
                pass
        return src

    def _make_ttgir(self, src, metadata, options):
        """Convert TTIR to TritonGPU IR with Metal-specific config.

        With full Triton: runs layout inference, coalescing, acceleration.
        Standalone: returns src unchanged.
        """
        if _HAS_TRITON:
            try:
                from triton.compiler import ttir_to_ttgir
                return ttir_to_ttgir(src, metadata, options.num_warps,
                                      options.threads_per_warp, options.num_stages)
            except ImportError:
                pass
        return src

    def _make_msl(self, src, metadata, options):
        """Convert TTGIR to MSL source code.

        This is where the Metal-specific code generation happens.
        Walks the MLIR module and emits Metal Shading Language.

        With full Triton: walks TTGIR MLIR operations.
        Standalone: uses the tracer-based MSL codegen.
        """
        if _HAS_TRITON and hasattr(src, 'get_ir'):
            # Full MLIR path -- walk the IR and emit MSL
            # This would use msl_codegen.MSLCodeGenerator
            # For now, fall back to standalone
            pass

        # Standalone: src is already MSL or needs no conversion
        if isinstance(src, str) and src.strip().startswith("#include"):
            return src  # Already MSL
        return src

    def _make_metallib(self, src, metadata, options):
        """Compile MSL source to Metal library bytes.

        Uses MTLDevice.makeLibrary(source:) via PyObjC.
        Returns the compiled library object for the launcher.
        """
        if not isinstance(src, str):
            return src

        from ..metal_utils import get_metal_device, compile_metal_source
        device = get_metal_device()
        library = compile_metal_source(device, src)

        # Store metadata for the launcher
        metadata["metal_library"] = library
        metadata["metal_device"] = device

        # Return a sentinel since the actual library is in metadata
        return b"metal_compiled"
